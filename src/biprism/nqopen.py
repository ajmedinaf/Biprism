"""NQ-Open support: one derived table, seeded random blocks, a fixed draw and disjointness checks.

``convert_parquet`` needs numpy and pyarrow (imported lazily); everything else is standard
library plus numpy. The original parquet files are never changed. The derived table is a
tab-separated file with the same columns the PopQA loader reads (``question``, ``group``,
``possible_answers``) plus the provenance columns ``source`` and ``source_index``.

NQ-Open has no taxonomy. Groups are therefore random blocks: every row is assigned to one of
``ceil(rows / block_size)`` blocks by a hash of the block seed and its position in the table.
Blocks carry no meaning; they only give the grouped bootstrap and the grouped folds a fixed,
preregistered unit of resampling. The hash is deliberately unrelated to the numpy permutation
that draws the development and evaluation rows (a first version used the same seed for both
and put the whole development draw into two blocks; see EXP-017).
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

BLOCK_SEED = 44
BLOCK_SIZE = 1000
DRAW_SEED = 42
AUDIT_SEED = 43
N_DEV = 1500
N_AUDIT = 40
N_EVAL_CANDIDATES = 12_000
COLUMNS = ["question", "group", "possible_answers", "source", "source_index"]


class NQOpenError(ValueError):
    """Raised when NQ-Open data or a draw breaks a rule."""


def normalize_question(question: str) -> str:
    return " ".join(question.lower().split())


def convert_parquet(
    train_path: str | Path,
    validation_path: str | Path,
    out_path: str | Path,
    block_seed: int = BLOCK_SEED,
    block_size: int = BLOCK_SIZE,
) -> dict:
    """Write the derived table once (train rows first, then validation rows)."""
    import pyarrow.parquet as pq

    target = Path(out_path)
    if target.exists():
        raise NQOpenError(f"derived table already exists: {target}")
    records = []
    for source, path in (("train", train_path), ("validation", validation_path)):
        table = pq.read_table(path).to_pydict()
        if set(table) != {"question", "answer"}:
            raise NQOpenError(f"unexpected columns in {path}: {sorted(table)}")
        for index, (question, answer) in enumerate(
            zip(table["question"], table["answer"], strict=True)
        ):
            answers = [str(a).strip() for a in answer if str(a).strip()]
            if not question.strip() or not answers:
                raise NQOpenError(f"empty question or answers at {source} row {index}")
            records.append((question.strip(), answers, source, index))
    n_blocks = -(-len(records) // block_size)
    block_of = [
        int.from_bytes(hashlib.sha256(f"{block_seed}:{i}".encode()).digest()[:8], "big") % n_blocks
        for i in range(len(records))
    ]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(COLUMNS)
        for position, (question, answers, source, index) in enumerate(records):
            writer.writerow(
                [
                    question,
                    f"block-{block_of[position]:03d}",
                    json.dumps(answers, ensure_ascii=False),
                    source,
                    index,
                ]
            )
    return {"rows": len(records), "blocks": n_blocks}


def usable_ids(rows: list[dict]) -> tuple[list[str], int]:
    """Row ids whose normalized question text occurs once in the whole table.

    Every row of a repeated text is dropped (the gold answers of repeats can disagree);
    the number of dropped rows is returned so it can be recorded."""
    counts: dict[str, int] = {}
    for row in rows:
        key = normalize_question(row["question"])
        counts[key] = counts.get(key, 0) + 1
    keep = [r["row_id"] for r in rows if counts[normalize_question(r["question"])] == 1]
    return keep, len(rows) - len(keep)


def build_draw(
    rows: list[dict],
    seed: int = DRAW_SEED,
    audit_seed: int = AUDIT_SEED,
    n_dev: int = N_DEV,
    n_audit: int = N_AUDIT,
    n_candidates: int = N_EVAL_CANDIDATES,
) -> dict:
    """Seeded draw: development rows, an audit subset and an ordered list of evaluation
    candidates. The evaluation sample is later taken as a prefix of the candidate list, so
    its size can be fixed after development without touching which rows come first."""
    import numpy as np

    pool, dropped = usable_ids(rows)
    if len(pool) < n_dev + n_candidates:
        raise NQOpenError("pool too small for the requested draw")
    order = np.random.default_rng(seed).permutation(len(pool))
    chosen = [pool[i] for i in order[: n_dev + n_candidates]]
    dev, candidates = chosen[:n_dev], chosen[n_dev:]
    pick = np.random.default_rng(audit_seed).choice(n_dev, size=n_audit, replace=False)
    audit = sorted(dev[i] for i in pick)
    body = {
        "dataset": "nqopen",
        "seed": seed,
        "audit_seed": audit_seed,
        "pool_rows": len(pool),
        "rows_dropped_repeated_question": dropped,
        "development": sorted(dev),
        "audit": audit,
        "evaluation_candidates": candidates,
        "rule": (
            "rows whose normalized question text occurs more than once are dropped; the rest "
            "are put in numpy default_rng(seed) permutation order; the first n_dev are "
            "development, the next n_candidates are the ordered evaluation candidates; audit "
            "rows are n_audit of the development rows (default_rng(audit_seed).choice)"
        ),
    }
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def check_disjoint(draw: dict, rows: list[dict], eval_size: int | None = None) -> None:
    """Raise unless development, evaluation and audit rows are disjoint by id and by
    normalized question text, the audit rows are inside development and no text repeats."""
    text = {r["row_id"]: normalize_question(r["question"]) for r in rows}
    dev = draw["development"]
    evaluation = draw["evaluation_candidates"][:eval_size]
    for name, ids in (("development", dev), ("evaluation", evaluation)):
        if len(set(ids)) != len(ids):
            raise NQOpenError(f"duplicate ids in {name}")
        if any(i not in text for i in ids):
            raise NQOpenError(f"unknown ids in {name}")
        if len({text[i] for i in ids}) != len(ids):
            raise NQOpenError(f"repeated question text in {name}")
    if set(dev) & set(evaluation):
        raise NQOpenError("development and evaluation share row ids")
    if {text[i] for i in dev} & {text[i] for i in evaluation}:
        raise NQOpenError("development and evaluation share question text")
    if not set(draw["audit"]) <= set(dev):
        raise NQOpenError("audit rows must be development rows")
    if set(draw["audit"]) & set(evaluation):
        raise NQOpenError("audit rows appear in evaluation")


def split_manifest(draw: dict) -> dict:
    """A split manifest the existing ``generate`` command can read (``development`` and
    ``evaluation`` id lists, the latter holding every ordered evaluation candidate)."""
    body = {
        "dataset": "nqopen",
        "draw_sha256": draw["sha256"],
        "development": sorted(draw["development"]),
        "evaluation": sorted(draw["evaluation_candidates"]),
    }
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def evaluation_draw(draw: dict, size: int) -> dict:
    """The evaluation sample: the first ``size`` ordered candidates."""
    if not 0 < size <= len(draw["evaluation_candidates"]):
        raise NQOpenError("evaluation size outside the candidate list")
    body = {
        "dataset": "nqopen",
        "draw_sha256": draw["sha256"],
        "size": size,
        "eval_draw": draw["evaluation_candidates"][:size],
    }
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def write_once(obj: dict, path: str | Path) -> Path:
    target = Path(path)
    if target.exists():
        raise NQOpenError(f"file already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    return target
