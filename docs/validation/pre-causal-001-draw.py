"""PRE-CAUSAL-001: fresh NQ-Open sample for the causal study (CPU only, no model).

Rule (fixed before any generation): take the derived table nq_open_all_v2.tsv, remove every row
that appears in the H1 draw (1,500 development rows and all 12,000 ordered evaluation
candidates, including the 4,000 candidates the held-out evaluation did not use), put the rest in
numpy default_rng(45) permutation order and keep the first N_CANDIDATES as the ordered
candidate list. The study sample is a prefix of that list.

python pre-causal-001-draw.py TABLE.tsv H1_DRAW.json OUT.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SEED = 45
N_CANDIDATES = 6000
N_STUDY = 3500


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def main(table: str, h1_draw: str, out: str) -> int:
    with Path(table).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    ids = [f"nqopen-{i:05d}" for i in range(len(rows))]
    text = {rid: normalize(row["question"]) for rid, row in zip(ids, rows, strict=True)}
    draw = json.loads(Path(h1_draw).read_text(encoding="utf-8"))
    used = set(draw["development"]) | set(draw["evaluation_candidates"])
    used_text = {text[i] for i in used}
    pool = [i for i in ids if i not in used and text[i] not in used_text]
    order = np.random.default_rng(SEED).permutation(len(pool))
    candidates = [pool[i] for i in order[:N_CANDIDATES]]
    study = candidates[:N_STUDY]
    assert len(set(candidates)) == len(candidates)
    assert not set(candidates) & used
    assert not {text[i] for i in candidates} & used_text
    assert len({text[i] for i in candidates}) == len(candidates)
    groups = {rows[int(i.split("-")[1])]["group"] for i in study}
    body = {
        "dataset": "nqopen",
        "seed": SEED,
        "table_sha256": hashlib.sha256(Path(table).read_bytes()).hexdigest(),
        "h1_draw_internal_sha256": draw["sha256"],
        "excluded_rows": len(used),
        "pool_rows": len(pool),
        "n_candidates": N_CANDIDATES,
        "n_study": N_STUDY,
        "study_groups": len(groups),
        "study": study,
        "candidates": candidates,
    }
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    Path(out).write_text(json.dumps(body, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in body.items() if k not in ("study", "candidates")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:4]))
