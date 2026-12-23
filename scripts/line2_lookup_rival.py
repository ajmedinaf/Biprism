"""Post hoc check of the Line 2 design: does the neutral-prompt answer determine the outcome?

    python scripts/line2_lookup_rival.py --run-dir <run> --split-seed 31415008 --out <new.json>

Needs the raw answers of a run (``answers.jsonl``), which are not in the repository.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from biprism.core.rivals import lookup_rival
from biprism.mis5_stage2 import split_groups

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run-dir", required=True, type=Path)
parser.add_argument("--split-seed", required=True, type=int)
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()

raw = (args.run_dir / "answers.jsonl").read_bytes()
items: dict[str, dict] = defaultdict(dict)
for line in raw.decode("utf-8").splitlines():
    row = json.loads(line)
    items[row["row_id"]][row["condition"]] = row
# Eligible rows of Line 2: both neutral answers correct and the instructed answer scorable.
rows = [
    v
    for v in items.values()
    if all(v[c]["letter"] == v[c]["key"] for c in "AC") and v["B"]["letter"] is not None
]
y = np.array([v["B"]["letter"] != v["B"]["key"] for v in rows])
held = split_groups(np.array([v["B"]["group"] for v in rows]), seed=args.split_seed)
rivals = {
    "chosen_letter": [v["B"]["letter"] for v in rows],
    "neutral_and_chosen_letter": [(v["A"]["letter"], v["B"]["letter"]) for v in rows],
}
result = {
    "status": "POST HOC; not preregistered; changes no verdict",
    "answers_sha256": hashlib.sha256(raw).hexdigest(),
    "rivals": {
        name: lookup_rival(
            [f for f, h in zip(facts, held, strict=True) if not h],
            y[~held],
            [f for f, h in zip(facts, held, strict=True) if h],
            y[held],
        )
        for name, facts in rivals.items()
    },
}
with args.out.open("x", encoding="utf-8", newline="\n") as handle:
    json.dump(result, handle, indent=2)
    handle.write("\n")
print(json.dumps(result["rivals"], indent=2))
