"""PRE-MIS-004 Stage 1: 7,500-item draw from NQ-Open (DRAFT, NOT RUN).

Protocol r2 section 6 and Amendment 1 point 1: draw seed 4128603, drawn from NQ-Open rows that have
never been used in any earlier experiment in this workspace. Exclusion = union of every ``nqopen-*``
row id that appears in any JSON or JSONL file under ``experiments/`` (calibration, stage 0, pilots,
earlier splits and draws). The output is write-once: the script refuses to overwrite an existing file.

Eligibility (drafted rule, see the open-decision list): the row has a non-empty question, a non-empty
group, and at least one gold answer. Items are returned sorted by row id; the draw is
``numpy.random.default_rng(DRAW_SEED).choice(eligible, size=N, replace=False)`` on that sorted list.

Usage (NOT to be executed until approved): ``python -m biprism.mis4_stage1_draw --lab-root <repo-root>``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

DRAW_SEED = 4128603  # Amendment 1, point 1
N_ITEMS = 7500  # protocol section 6
DATASET = "nqopen"
DATASET_FILE = Path("dataset") / "NQ-Open" / "nq_open_all_v2.tsv"
OUTPUT = Path("experiments") / "Splits" / "mis4-stage1-ids.json"
ID_PATTERN = re.compile(r"nqopen-\d{5}")


SPLIT_NAME = re.compile(r"split|ids?|draw|manifest|sample", re.IGNORECASE)
TEXT_EXTS = {".json", ".jsonl", ".txt", ".csv", ".tsv", ".md", ".py"}
SKIP_DIRS = {".venv", "venv", "node_modules", ".git", "__pycache__", ".pytest_cache", ".obsidian", "dataset"}


def _ids_in(path: Path) -> set[str]:
    return set(ID_PATTERN.findall(path.read_text(encoding="utf-8", errors="replace")))


def _walk(base: Path):
    """Files under ``base`` skipping vendored, cache and dataset folders (the dataset holds every row)."""
    for path in base.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_EXTS:
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(base).parts):
            continue
        yield path


def exclusion_sources(lab_root: Path) -> dict[str, dict]:
    """Every nqopen id referenced by an earlier study, grouped by source (owner decision, 2026-12-11).

    Sources:
    - ``experiments``: every JSON/JSONL/TXT/CSV/TSV/MD/PY file under experiments/ (raw runs, labels, splits).
    - ``docs/preregistration``: every file in the preregistration folder, in the Biprism-causal workspace.
    - ``split_or_id_files``: every file whose NAME matches split, id, draw, manifest or sample, anywhere under
      workspace/ or docs/, outside experiments/ and the dataset folder.
    The dataset file itself is never scanned: it contains every row by construction.
    """
    sources: dict[str, dict] = {}
    exp = lab_root / "experiments"
    ids_exp: set[str] = set()
    n_exp = 0
    for path in _walk(exp):
        n_exp += 1
        ids_exp |= _ids_in(path)
    sources["experiments"] = {"files_scanned": n_exp, "ids": ids_exp}

    prereg = lab_root / "workspace" / "Biprism-causal" / "docs" / "preregistration"
    ids_prereg: set[str] = set()
    n_prereg = 0
    if prereg.is_dir():
        for path in prereg.rglob("*"):
            if path.is_file():
                n_prereg += 1
                ids_prereg |= _ids_in(path)
    sources["docs/preregistration"] = {"files_scanned": n_prereg, "ids": ids_prereg}

    ids_split: set[str] = set()
    n_split = 0
    for base in (lab_root / "workspace", lab_root / "docs"):
        for path in _walk(base):
            if path.is_relative_to(exp) or not SPLIT_NAME.search(path.name):
                continue
            if path.is_relative_to(prereg):
                continue  # already counted above
            n_split += 1
            ids_split |= _ids_in(path)
    sources["split_or_id_files"] = {"files_scanned": n_split, "ids": ids_split}
    return sources


def used_row_ids(lab_root: Path) -> set[str]:
    """Union of all exclusion sources."""
    out: set[str] = set()
    for src in exclusion_sources(lab_root).values():
        out |= src["ids"]
    return out


def eligible_ids(rows: list[dict]) -> list[str]:
    """Row ids with a question, a group and at least one gold answer, sorted."""
    out = []
    for row in rows:
        if not row.get("question", "").strip() or not row.get("group", "").strip():
            continue
        answers = json.loads(row.get("possible_answers") or "[]")
        if answers:
            out.append(row["row_id"])
    return sorted(out)


def draw(eligible: list[str], excluded: set[str], n: int = N_ITEMS, seed: int = DRAW_SEED) -> list[str]:
    """Sample ``n`` ids without replacement from eligible rows that are not excluded."""
    pool = [rid for rid in eligible if rid not in excluded]
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} unused eligible rows, need {n}")
    rng = np.random.default_rng(seed)
    picked = rng.choice(np.array(pool), size=n, replace=False)
    return sorted(str(x) for x in picked)


def main(argv: list[str] | None = None) -> int:
    from biprism.data import load_rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", required=True, type=Path)
    args = parser.parse_args(argv)
    root: Path = args.lab_root
    out = root / OUTPUT
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {out}")

    rows = load_rows(DATASET, root / DATASET_FILE)
    sources = exclusion_sources(root)
    excluded = set().union(*(s["ids"] for s in sources.values()))
    eligible = eligible_ids(rows)
    ids = draw(eligible, excluded)

    payload = {
        "protocol": "PRE-MIS-004-STAGE1-PROTOCOL-r2-2026-12-11.md",
        "amendments": [
            "PRE-MIS-004-STAGE1-PROTOCOL-r2-AMENDMENT-1-2026-12-11.md",
            "PRE-MIS-004-STAGE1-PROTOCOL-r2-AMENDMENT-2-2026-12-11.md",
            "PRE-MIS-004-STAGE1-PROTOCOL-r2-AMENDMENT-3-2026-12-11.md",
        ],
        "draw_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dataset": DATASET,
        "dataset_file": str(DATASET_FILE).replace("\\", "/"),
        "dataset_sha256": hashlib.sha256((root / DATASET_FILE).read_bytes()).hexdigest(),
        "draw_seed": DRAW_SEED,
        "n_items": N_ITEMS,
        "total_rows": len(rows),
        "eligible_rows": len(eligible),
        "excluded_previously_used_ids": len(excluded),
        "exclusion_sources": {k: {"files_scanned": v["files_scanned"], "ids": len(v["ids"])} for k, v in sources.items()},
        "ids": ids,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:  # 'x': write-once
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(f"wrote {out} with {len(ids)} ids")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
