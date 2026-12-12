"""PRE-GEN-001: fresh NQ-Open sample for the predictive part (CPU only, no model).

Rule (fixed before any generation): take the derived table nq_open_all_v2.tsv, remove every row
of the H1 draw (1,500 development rows and all 12,000 ordered evaluation candidates) and every
one of the 6,000 ordered candidates of the PRE-CAUSAL-001 draw, together with any row whose
normalised question text equals one of them; put the rest in numpy default_rng(46) permutation
order and keep the first N_CANDIDATES as the ordered candidate list. The predictive evaluation
sample is the first N_STUDY of that list; the rest is reserve and is not used.

python pre-gen-001-draw.py TABLE.tsv H1_DRAW.json CAUSAL_DRAW.json OUT.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SEED = 46
N_CANDIDATES = 10000
N_STUDY = 8000


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def draw(rows: list[dict], h1: dict, causal: dict) -> dict:
    ids = [f"nqopen-{i:05d}" for i in range(len(rows))]
    text = {rid: normalize(row["question"]) for rid, row in zip(ids, rows, strict=True)}
    used = set(h1["development"]) | set(h1["evaluation_candidates"]) | set(causal["candidates"])
    used_text = {text[i] for i in used}
    pool = [i for i in ids if i not in used and text[i] not in used_text]
    if len(pool) < N_CANDIDATES:
        raise SystemExit(f"pool of {len(pool)} rows is smaller than {N_CANDIDATES}")
    order = np.random.default_rng(SEED).permutation(len(pool))
    candidates = [pool[i] for i in order[:N_CANDIDATES]]
    study = candidates[:N_STUDY]
    assert len(set(candidates)) == len(candidates)
    assert not set(candidates) & used
    assert not {text[i] for i in candidates} & used_text
    assert len({text[i] for i in candidates}) == len(candidates)
    groups = {rows[int(i.split("-")[1])]["group"] for i in study}
    return {
        "dataset": "nqopen",
        "seed": SEED,
        "h1_draw_internal_sha256": h1["sha256"],
        "causal_draw_internal_sha256": causal["sha256"],
        "excluded_rows": len(used),
        "pool_rows": len(pool),
        "n_candidates": N_CANDIDATES,
        "n_study": N_STUDY,
        "study_groups": len(groups),
        "study": study,
        "candidates": candidates,
    }


def main(table: str, h1_draw: str, causal_draw: str, out: str) -> int:
    with Path(table).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    h1 = json.loads(Path(h1_draw).read_text(encoding="utf-8"))
    causal = json.loads(Path(causal_draw).read_text(encoding="utf-8"))
    body = draw(rows, h1, causal)
    body["table_sha256"] = hashlib.sha256(Path(table).read_bytes()).hexdigest()
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    target = Path(out)
    if target.exists():
        raise SystemExit(f"{out} already exists")
    target.write_text(json.dumps(body, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in body.items() if k not in ("study", "candidates")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:5]))
