"""PRE-MIS-006 (Line 1 black-box baselines): 3,000-item draw from NQ-Open, disjoint from every earlier study.

Seed 20261226 (owner decision, 2026-12-22). The exclusion set is the Stage 1 exclusion scan (every
``nqopen-*`` id in the lab folder) plus every id of the PRE-MIS-005 Stage 2 split, so the sample does
not overlap with Stage 2. Write-once output. Run on the lab machine, after approval:
    python -m biprism.mis6_draw --lab-root <lab-root>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from biprism.mis4_stage1_draw import DATASET, DATASET_FILE, eligible_ids, exclusion_sources
from biprism.mis5_draw import OUTPUT as STAGE2_SPLIT
from biprism.mis5_draw import draw_ids

N_ITEMS = 5000  # amendment 1 (2026-12-22); was 3,000
DRAW_SEED = 20261226
OUTPUT = Path("experiments") / "Splits" / "mis6-line1-ids.json"
PROTOCOL = "PRE-MIS-006-LINE1-BASELINES-2026-12-22.md"


def main(argv: list[str] | None = None) -> int:
    from biprism.data import load_rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", required=True, type=Path)
    args = parser.parse_args(argv)
    root: Path = args.lab_root
    out = root / OUTPUT
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {out}")
    stage2 = root / STAGE2_SPLIT
    if not stage2.exists():
        raise SystemExit(
            "the PRE-MIS-005 split must exist first (mis5_draw), so that it can be excluded"
        )

    rows = load_rows(DATASET, root / DATASET_FILE)
    sources = exclusion_sources(root)
    excluded = set().union(*(s["ids"] for s in sources.values()))
    stage2_ids = set(json.loads(stage2.read_text(encoding="utf-8"))["ids"])
    excluded |= stage2_ids
    eligible = eligible_ids(rows)
    ids = draw_ids(eligible, excluded, n=N_ITEMS, seed=DRAW_SEED)
    payload = {
        "protocol": PROTOCOL,
        "draw_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dataset": DATASET,
        "dataset_sha256": hashlib.sha256((root / DATASET_FILE).read_bytes()).hexdigest(),
        "draw_seed": DRAW_SEED,
        "n_items": N_ITEMS,
        "eligible_rows": len(eligible),
        "excluded_ids": len(excluded),
        "excluded_stage2_ids": len(stage2_ids),
        "ids": ids,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(f"wrote {out} with {len(ids)} ids")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
