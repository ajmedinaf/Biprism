"""Equivalence of two sampled answers in Spanish, for self-consistency and semantic entropy.

Two answers are equivalent when neither direction is a contradiction and the two directions are not
both neutral. This is the non-strict criterion of the semantic-entropy literature. The PRE-RAG-001
pilot chose it over mutual entailment, which split plain paraphrases into different meanings and so
would have made the black-box baseline weaker than it is.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from biprism.rag.text_es import equivalent_es, is_abstention_es

ENTAILMENT, NEUTRAL, CONTRADICTION = "entailment", "neutral", "contradiction"
Relation = Callable[[str, str], str]


def answer_equivalence(relation: Relation) -> Callable[[str, str], bool]:
    """Same meaning: equal after normalisation, both abstain, or related by the NLI model."""

    def equivalent(a: str, b: str) -> bool:
        silent = (not a or is_abstention_es(a), not b or is_abstention_es(b))
        if any(silent):
            return all(silent)
        if equivalent_es(a, b):
            return True
        found = (relation(a, b), relation(b, a))
        return CONTRADICTION not in found and found != (NEUTRAL, NEUTRAL)

    return equivalent


def load_relation(model_dir: str | Path, device: str = "cuda") -> Relation:
    """``relation(premise, hypothesis)`` for a local checkpoint; labels come from its config."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    if set(labels.values()) != {ENTAILMENT, NEUTRAL, CONTRADICTION}:
        raise ValueError(f"unexpected labels in the entailment model: {labels}")

    def relation(premise: str, hypothesis: str) -> str:
        batch = tokenizer(premise, hypothesis, return_tensors="pt", truncation=True)
        with torch.inference_mode():
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
        return labels[int(logits.argmax(dim=-1).item())]

    return relation
