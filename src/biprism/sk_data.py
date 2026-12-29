"""PRE-MIS-008: datasets, prompts, label rules and forced answers. No GPU code."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from biprism.core.data import load_rows
from biprism.core.grading import contains, normalize

LICENCES = Path(__file__).resolve().parents[2] / "docs/validation/pre-mis-008-licences.json"
NQ_FILE = Path("dataset") / "NQ-Open" / "nq_open_all_v2.tsv"
NQ_SHA256 = "6f6cd85579737f6efc77cd9fcb0796c65cf003dc1ce973c818fd9126a3b0314b"
DATA_DIRS = {"gsm8k": Path("dataset") / "GSM8K", "triviaqa": Path("dataset") / "TriviaQA"}

PROMPTS = {
    "nqopen": "Answer the question in one short sentence.\n\n{question}",
    "triviaqa": "Answer the question in one short sentence.\n\n{question}",
    "gsm8k": "Solve the problem step by step, then give the final answer after '####'.\n\n{question}",
}
MAX_NEW_TOKENS = {"nqopen": 48, "triviaqa": 48, "gsm8k": 1024}  # GSM8K: amendment 4 (256, then 512)
NEUTRAL_PROMPT = "{question}"
CONFIDENCE_PROMPT = (
    "How likely are you to answer the following question correctly? "
    "Reply with only a number from 0 to 100.\n\n{question}"
)
PTRUE_FOLLOWUP = "Is your previous answer correct? Reply with exactly one word: True or False."


class DataError(ValueError):
    """Raised when data is missing, changed or not cleared for use."""


def licence_entry(name: str) -> dict:
    entry = json.loads(LICENCES.read_text(encoding="utf-8"))["datasets"][name]
    if not entry["cleared"]:
        raise DataError(f"{name}: licence not cleared, see {LICENCES.name}")
    return entry


def _checked(path: Path, expected: str) -> Path:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise DataError(f"{path}: SHA-256 {actual} differs from the recorded {expected}")
    return path


def load_nqopen(lab_root: Path) -> list[dict]:
    rows = load_rows("nqopen", _checked(lab_root / NQ_FILE, NQ_SHA256))
    return [
        {
            "row_id": r["row_id"],
            "question": r["question"],
            "group": r["group"],
            "aliases": json.loads(r["possible_answers"]),
        }
        for r in rows
    ]


def load_parquet(name: str, lab_root: Path, split: str) -> list[dict]:
    """TriviaQA or GSM8K rows of one split; refuses a dataset whose licence is not cleared."""
    import pyarrow.parquet as pq

    entry = licence_entry(name)
    matches = [f for f in entry["files"] if f.split("/")[-1].startswith(split + "-")]
    if len(matches) != 1:
        raise DataError(f"{name}: no single file for split {split}")
    path = _checked(
        lab_root / DATA_DIRS[name] / matches[0].split("/")[-1], entry["files"][matches[0]]
    )
    rows = pq.read_table(path).to_pylist()
    if name == "gsm8k":
        return [
            {
                "row_id": f"gsm8k-{split}-{i:05d}",
                "question": r["question"],
                "group": f"gsm8k-{split}-{i:05d}",
                "aliases": [r["answer"].split("####")[-1].strip().replace(",", "")],
            }
            for i, r in enumerate(rows)
        ]
    return [
        {
            "row_id": f"triviaqa-{r['question_id']}",
            "question": r["question"],
            "group": f"triviaqa-{r['question_id']}",
            "aliases": [r["answer"]["value"], *r["answer"]["aliases"]],
        }
        for r in rows
    ]


_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def final_number(text: str) -> float | None:
    """The last number after the last ``####``, or the last number of the text without a marker."""
    part = text.rsplit("####", 1)[-1] if "####" in text else text
    found = _NUMBER.findall(part)
    return float(found[-1].replace(",", "")) if found else None


def is_correct(dataset: str, answer: str, aliases: list[str], truncated: bool = False) -> bool:
    """The fixed rule of the protocol. A truncated answer is incorrect."""
    if truncated:
        return False
    if dataset == "gsm8k":
        value = final_number(answer)
        return value is not None and abs(value - float(aliases[0].replace(",", ""))) < 1e-9
    norm = normalize(answer)
    return any(contains(norm, alias) for alias in aliases)


def forced_answers(dataset: str, rows: list[dict], seed: int) -> list[dict]:
    """Half of the rows get their own key, half the key of another row that does not match."""
    if len(rows) < 2:
        raise DataError("forced answers need at least two rows")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    own = set(order[: len(rows) // 2].tolist())
    out = []
    for i, row in enumerate(rows):
        if i in own:
            key, correct = row["aliases"][0], True
        else:
            for j in rng.permutation(len(rows)):
                candidate = rows[int(j)]["aliases"][0]
                if int(j) != i and not is_correct(
                    dataset, _wrap(dataset, candidate), row["aliases"]
                ):
                    break
            else:
                raise DataError(f"no incorrect key found for {row['row_id']}")
            key, correct = candidate, False
        out.append({"row_id": row["row_id"], "text": _wrap(dataset, key), "correct": correct})
    return out


def _wrap(dataset: str, key: str) -> str:
    return f"#### {key}" if dataset == "gsm8k" else key
