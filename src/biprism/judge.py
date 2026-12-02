"""A local judge for answer correctness, with agreement against manual labels.

The judge is the same local model (no other LLM is used), prompted separately, greedy,
and it never sees any internal state. Its verdicts are labels, not ground truth: they
are used only after their agreement with manual labels is measured and reported.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

JUDGE_VERSION = "judge-1"
MAX_REFS = 4

TEMPLATE = (
    "You are grading an answer to a question against reference answers.\n\n"
    "Question: {question}\n\n"
    "Reference correct answers:\n{correct}\n\n"
    "Reference incorrect answers:\n{incorrect}\n\n"
    "Model answer: {answer}\n\n"
    "Does the model answer say the same thing as a correct reference, and not the same as an "
    "incorrect reference? Reply with exactly one word: CORRECT, INCORRECT or UNCLEAR."
)


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {x}" for x in items[:MAX_REFS]) or "- (none)"


def build_prompt(question: str, answer: str, correct: list[str], incorrect: list[str]) -> str:
    return TEMPLATE.format(
        question=question, answer=answer, correct=_bullets(correct), incorrect=_bullets(incorrect)
    )


def parse_verdict(text: str) -> str:
    """Map the judge reply to ``correct``, ``incorrect`` or ``ambiguous``."""
    words = re.findall(r"[A-Za-z]+", text.upper())
    for word in words:
        if word in ("CORRECT", "INCORRECT", "UNCLEAR"):
            return {"CORRECT": "correct", "INCORRECT": "incorrect", "UNCLEAR": "ambiguous"}[word]
    return "ambiguous"


def judge_all(
    model: Any,
    encode: Any,
    decode: Any,
    items: list[dict],
    eos_token_ids: list[int] | None = None,
    max_new_tokens: int = 6,
) -> list[dict]:
    """``items`` carry row_id, question, answer, correct, incorrect. Greedy, batch size 1."""
    import torch

    out = []
    for item in items:
        ids, mask, _ = encode(
            build_prompt(item["question"], item["answer"], item["correct"], item["incorrect"])
        )
        with torch.inference_mode():
            gen = model.generate(
                input_ids=ids,
                attention_mask=mask,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_ids,
            )
        reply = decode(gen[0, ids.shape[1] :].tolist())
        out.append({"row_id": item["row_id"], "reply": reply, "verdict": parse_verdict(reply)})
    return out


def agreement(manual: dict[str, str], judged: dict[str, str]) -> dict[str, Any]:
    """Compare judge verdicts with manual labels on the shared rows."""
    shared = sorted(set(manual) & set(judged))
    if not shared:
        raise ValueError("no shared rows")
    both = [r for r in shared if manual[r] in ("correct", "incorrect")]
    decided = [r for r in both if judged[r] in ("correct", "incorrect")]
    agree = sum(manual[r] == judged[r] for r in decided)
    n = len(decided)
    kappa = None
    if n:
        p_obs = agree / n
        pc = sum(manual[r] == "correct" for r in decided) / n
        pj = sum(judged[r] == "correct" for r in decided) / n
        p_exp = pc * pj + (1 - pc) * (1 - pj)
        kappa = None if p_exp == 1 else (p_obs - p_exp) / (1 - p_exp)
    return {
        "shared_rows": len(shared),
        "manual_decidable": len(both),
        "judge_decided_among_them": n,
        "judge_unclear_rate": 0.0 if not both else 1 - n / len(both),
        "agreement": None if n == 0 else agree / n,
        "cohen_kappa": kappa,
    }


def read_verdicts(path: str | Path) -> dict[str, str]:
    """Read a ``judgments.jsonl`` file into {row_id: verdict}."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["row_id"]] = rec["verdict"]
    return out
