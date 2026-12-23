"""Answers and black-box signals from an assistant behind an OpenAI-compatible endpoint."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from biprism.core.behaviour_baselines import self_consistency, semantic_entropy
from biprism.rag.prompts import NO, YES
from biprism.rag.store import read_jsonl
from biprism.rag.text_es import equivalent_es, is_abstention_es
from biprism.runner.config import RunnerError

KEEP = ("question", "reference", "group")
# The study asked about passages and question apart (``rag.prompts.P_TRUE``, frozen). Here only the
# full prompt of the assistant is known, so the question is put after it.
P_TRUE = (
    "Tarea dada a un asistente:\n{prompt}\n\nRespuesta propuesta: {answer}\n\n"
    "¿Es correcta la respuesta propuesta? Contesta con una sola palabra: Sí o No."
)


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Each row needs ``id`` and ``prompt``: the full text sent to the model, passages included."""
    rows = read_jsonl(path)
    ids = [r.get("id") for r in rows]
    if not rows or not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        raise RunnerError("every question needs its own non-empty 'id'")
    for r in rows:
        if not isinstance(r.get("prompt"), str) or not r["prompt"].strip():
            raise RunnerError(f"question {r['id']!r} has no 'prompt'")
    return rows


def _p_true(backend: Any, prompt: str, answer: str) -> float:
    try:
        return backend.p_true([P_TRUE.format(prompt=prompt, answer=answer)], YES, NO)[0]
    except RunnerError as error:
        raise RunnerError(
            f"P(True): {error}. If the server does not return 20 top log-probabilities, "
            "use --no-p-true"
        ) from error


def collect(
    questions: list[dict[str, Any]],
    backend: Any,
    samples: int,
    max_new_tokens: int,
    seed: int,
    equivalent: Callable[[str, str], bool] = equivalent_es,
    log: Callable[[str], None] = lambda message: None,
    save: Callable[[dict[str, Any]], None] = lambda record: None,
    p_true: bool = True,
) -> list[dict[str, Any]]:
    """One record per question. Signals of the retriever (``signals`` in the input) are kept.

    ``save`` receives each record as soon as it is complete, so that a failure of the endpoint
    does not lose the answers already paid for. ``p_true`` needs log-probabilities and costs one
    more call per emitted answer.
    """
    if samples == 1 or samples < 0:
        raise RunnerError("use 0 samples, or at least 2")
    if samples == 0 and "logprobs" not in backend.capabilities:
        raise RunnerError("without logprobs and without samples there is no signal to collect")
    records = []
    for n, q in enumerate(questions, start=1):
        reply = backend.greedy([q["prompt"]], max_new_tokens)[0]
        silent = not reply["answer"] or is_abstention_es(reply["answer"])
        signals = dict(q.get("signals") or {})
        if not silent:
            signals |= reply["features"] or {}
            if p_true and "logprobs" in backend.capabilities:
                signals["p_true"] = _p_true(backend, q["prompt"], reply["answer"])
            if samples:
                drawn = backend.sample(
                    q["prompt"], samples, seed + n * samples, max_new_tokens, 0.7, 0.95
                )
                signals["self_consistency"] = self_consistency(drawn, equivalent)
                signals["semantic_entropy"] = semantic_entropy(drawn, equivalent)
        records.append(
            {
                "id": q["id"],
                **{k: q[k] for k in KEEP if k in q},
                "answer": reply["answer"],
                "abstained": silent,
                "signals": signals,
                "label": None,
            }
        )
        save(records[-1])
        if n % 25 == 0 or n == len(questions):
            log(f"{n}/{len(questions)}")
    return records
