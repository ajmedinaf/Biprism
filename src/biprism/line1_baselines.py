"""Line 1 black-box baselines runner (Phase 2.1): self-consistency and semantic entropy.

The owner's runbook fixes the choices: generator Gemma 3 4B IT, k = 5 samples per question, and the
entailment checkpoint ``MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`` at the revision
below. Semantic entropy uses bidirectional entailment, with a shortcut when two answers already
match after normalisation. Normalised equality alone is reported as a sensitivity analysis.

This module takes the sampler (question -> k answers) and the entailment function as arguments, so
the logic is tested on CPU with fakes. ``load_entailment`` loads the checkpoint and is run only on
the lab machine; it was not run here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from biprism.behaviour_baselines import (
    entailment_equivalence,
    normalized_equivalence,
    self_consistency,
    semantic_entropy,
)

GENERATOR_ID = "google/gemma-3-4b-it"
K_SAMPLES = 5
ENTAILMENT_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
ENTAILMENT_REVISION = "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7"  # verified on the Hub, 2026-12-22


def score_question(samples: Sequence[str], entails: Callable[[str, str], bool]) -> dict[str, float]:
    """Scores for one question from its k samples.

    ``semantic_entropy`` and ``self_consistency`` use the primary equivalence (normalised match,
    then bidirectional entailment). ``*_normalized_only`` are the sensitivity analysis.
    """
    if len(samples) != K_SAMPLES:
        raise ValueError(f"expected {K_SAMPLES} samples, got {len(samples)}")
    primary = entailment_equivalence(entails)
    return {
        "self_consistency": self_consistency(samples, primary),
        "semantic_entropy": semantic_entropy(samples, primary),
        "self_consistency_normalized_only": self_consistency(samples, normalized_equivalence),
        "semantic_entropy_normalized_only": semantic_entropy(samples, normalized_equivalence),
    }


def run_baselines(
    questions: Sequence[str],
    sampler: Callable[[str], Sequence[str]],
    entails: Callable[[str, str], bool],
) -> list[dict]:
    """Score every question. ``sampler`` must return exactly K_SAMPLES answers per question."""
    rows = []
    for question in questions:
        samples = list(sampler(question))
        rows.append({"question": question, "samples": samples, **score_question(samples, entails)})
    return rows


def load_entailment(local_path: str):
    """Return ``entails(premise, hypothesis) -> bool`` for the pinned checkpoint.

    ``local_path`` is a directory already downloaded at ``ENTAILMENT_REVISION`` on the lab machine.
    The entailment label is read from the model config, not assumed by index. Not run here.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(local_path)
    model = AutoModelForSequenceClassification.from_pretrained(local_path).eval()
    labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    matches = [k for k, v in labels.items() if v == "entailment"]
    if len(matches) != 1:
        raise ValueError(f"cannot find a unique entailment label in {labels}")
    entail_index = matches[0]

    def entails(premise: str, hypothesis: str) -> bool:
        batch = tokenizer(premise, hypothesis, return_tensors="pt", truncation=True)
        with torch.inference_mode():
            logits = model(**batch).logits
        return int(logits.argmax(dim=-1).item()) == entail_index

    return entails
