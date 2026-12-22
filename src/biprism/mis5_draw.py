"""PRE-MIS-005 (Stage 2): 7,500-item draw from NQ-Open, disjoint from every earlier study.

Same rules as the Stage 1 draw (``biprism.mis4_stage1_draw``), with the seed fixed by PRE-MIS-005
section 4 (``DRAW_SEED = 20261222``). The exclusion set is the union of every ``nqopen-*`` row id
found in the lab folder: earlier experiments, calibration, Stage 0, Stage 1 and the earlier draws.
Write-once: the script refuses to overwrite its output.

Run on the lab machine only, after the owner approves the run:
    python -m biprism.mis5_draw --lab-root <lab-root>

The functions below take arrays and sets, so they can be tested with synthetic data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from biprism.mis4_stage1_draw import DATASET, DATASET_FILE, eligible_ids, exclusion_sources
from biprism.mis5_stage2 import DRAW_SEED

N_ITEMS = 7500  # PRE-MIS-005 section 4
OUTPUT = Path("experiments") / "Splits" / "mis5-stage2-ids.json"
PROTOCOL = "PRE-MIS-005-STAGE2-2026-12-22.md"


def draw_ids(
    eligible: list[str], excluded: set[str], n: int = N_ITEMS, seed: int = DRAW_SEED
) -> list[str]:
    """Sample ``n`` ids without replacement from eligible rows that are not excluded. Sorted output."""
    import numpy as np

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
    ids = draw_ids(eligible, excluded)
    payload = {
        "protocol": PROTOCOL,
        "draw_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dataset": DATASET,
        "dataset_sha256": hashlib.sha256((root / DATASET_FILE).read_bytes()).hexdigest(),
        "draw_seed": DRAW_SEED,
        "n_items": N_ITEMS,
        "total_rows": len(rows),
        "eligible_rows": len(eligible),
        "excluded_previously_used_ids": len(excluded),
        "exclusion_sources": {
            k: {"files_scanned": v["files_scanned"], "ids": len(v["ids"])}
            for k, v in sources.items()
        },
        "ids": ids,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:  # write-once
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(f"wrote {out} with {len(ids)} ids")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
