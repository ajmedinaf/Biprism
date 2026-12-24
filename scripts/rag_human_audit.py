"""Agreement of the author's 100 hand labels with the automatic labels and the judge of PRE-RAG-001.

    python scripts/rag_human_audit.py        # writes docs/validation/pre-rag-001-human-audit.json

Reads the filled rows of the two sheets in fixtures/pre-rag-001/. Post hoc: it changes no label,
metric or verdict. Standard library only.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "docs" / "validation"
SHEETS = {"A": "boe", "B": "debian-handbook"}
CODES = {"c": "correct", "i": "incorrect", "a": "ambiguous"}
COLUMN = "label (c/i/a)"


def agreement(pairs: list[tuple[str, str]]) -> dict:
    """Share of equal labels with a 95% Wilson interval, and Cohen's kappa."""
    n = len(pairs)
    same = sum(a == b for a, b in pairs)
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(left[k] * right[k] for k in left) / n**2
    z = 1.959964
    middle = (same / n + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(same / n * (1 - same / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {
        "rows": n,
        "agree": same,
        "agreement": round(same / n, 4),
        "agreement_wilson95": [round(middle - half, 4), round(min(1.0, middle + half), 4)],
        "kappa": round((same / n - chance) / (1 - chance), 4),
    }


def human_labels(corpus: str) -> dict[str, str]:
    path = ROOT / "fixtures" / "pre-rag-001" / SHEETS[corpus] / "test-sheet.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    return {r["id"]: CODES[r[COLUMN].strip().lower()] for r in rows if r[COLUMN].strip()}


def compare(human: dict[str, str], stored: dict[str, dict]) -> dict:
    def pairs(field: str, decided: bool) -> list[tuple[str, str]]:
        both = [(label, stored[i][field]) for i, label in human.items()]
        return [p for p in both if not decided or "ambiguous" not in p]

    judge = Counter(pairs("judge", decided=True))
    wrong = judge["incorrect", "correct"] + judge["incorrect", "incorrect"]
    right = judge["correct", "correct"] + judge["correct", "incorrect"]
    return {
        "human_labels": dict(sorted(Counter(human.values()).items())),
        "automatic_three_classes": agreement(pairs("label", decided=False)),
        "automatic_decided": agreement(pairs("label", decided=True)),
        "judge_decided": agreement(pairs("judge", decided=True)),
        "judge_accepted_wrong": [judge["incorrect", "correct"], wrong],
        "judge_accepted_correct": [judge["correct", "correct"], right],
        "differences_from_automatic": [
            {"id": i, "human": label, "automatic": stored[i]["label"], "judge": stored[i]["judge"]}
            for i, label in human.items()
            if label != stored[i]["label"]
        ],
    }


def result() -> dict:
    text = (VAL / "pre-rag-001-blind-labels.jsonl").read_text(encoding="utf-8")
    stored = {r["id"]: r for r in map(json.loads, text.splitlines())}
    human = {corpus: human_labels(corpus) for corpus in SHEETS}
    return {
        "status": "POST HOC; not preregistered; changes no label, metric or verdict",
        "labeller": "the author, by hand and blind, by the author's statement of 2026-12-24",
        "rows": "first 50 rows of each sheet, all from the first test set",
        **{corpus: compare(human[corpus], stored) for corpus in SHEETS},
        "all": compare(human["A"] | human["B"], stored),
    }


if __name__ == "__main__":
    text = json.dumps(result(), indent=2) + "\n"
    (VAL / "pre-rag-001-human-audit.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)
