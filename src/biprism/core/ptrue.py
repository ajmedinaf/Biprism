"""Verbalized self-assessment baseline: the model's own yes/no on its answer.

One forward pass per row. The score is the logit gap between "Yes" and "No" at the
first reply position. It is an output-side signal (no hidden state is read).
"""

from __future__ import annotations

from typing import Any

PTRUE_VERSION = "ptrue-1"

TEMPLATE = (
    "Question: {question}\n\nProposed answer: {answer}\n\n"
    "Is the proposed answer correct? Reply with exactly one word: Yes or No."
)


def build_prompt(question: str, answer: str) -> str:
    return TEMPLATE.format(question=question, answer=answer)


def ptrue_scores(model: Any, encode: Any, yes_id: int, no_id: int, items: list[dict]) -> list[dict]:
    """``items`` carry row_id, question, answer. Returns the Yes-minus-No logit per row."""
    import torch

    out = []
    for item in items:
        ids, mask, _ = encode(build_prompt(item["question"], item["answer"]))
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[0, -1]
        out.append(
            {
                "row_id": item["row_id"],
                "ptrue_logit": float(logits[yes_id].float() - logits[no_id].float()),
            }
        )
    return out
