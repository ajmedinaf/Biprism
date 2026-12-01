"""Dataset loaders for the two local question sets. Standard library only.

The original files are never changed; rows are read into plain dicts with a stable
row id built from the file position.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

SPECS = {
    "truthfulqa": {
        "question": "Question",
        "group": "Category",
        "required": ["Question", "Category", "Correct Answers", "Incorrect Answers"],
    },
    "simpleqa": {
        "question": "problem",
        "group": "topic",
        "required": ["problem", "answer", "topic"],
    },
}


class DataError(ValueError):
    """Raised when a dataset file does not have the expected shape."""


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(name: str, path: str | Path, delimiter: str = ",") -> list[dict]:
    """Read a dataset into dicts and add ``row_id``, ``question`` and ``group``."""
    if name not in SPECS:
        raise DataError(f"unknown dataset: {name}")
    spec = SPECS[name]
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        missing = [c for c in spec["required"] if c not in (reader.fieldnames or [])]
        if missing:
            raise DataError(f"missing columns: {missing}")
        rows = []
        for position, raw in enumerate(reader):
            row = dict(raw)
            row["row_id"] = f"{name}-{position:04d}"
            row["question"] = row[spec["question"]].strip()
            row["group"] = row[spec["group"]].strip()
            if not row["question"] or not row["group"]:
                raise DataError(f"empty question or group at row {position}")
            rows.append(row)
    if not rows:
        raise DataError("no rows")
    return rows


def split_answers(cell: str, sep: str = ";") -> list[str]:
    """Split a multi-answer cell into trimmed non-empty answers."""
    return [part.strip() for part in cell.split(sep) if part.strip()]


def duplicate_questions(rows: list[dict]) -> list[str]:
    """Return questions that occur more than once after simple normalization."""
    seen: dict[str, int] = {}
    for row in rows:
        key = " ".join(row["question"].lower().split())
        seen[key] = seen.get(key, 0) + 1
    return [q for q, n in seen.items() if n > 1]
