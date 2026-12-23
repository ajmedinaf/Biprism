"""Post hoc look at PRE-REL-002: which part of the baseline leaves little for the state to add?

    python -m biprism.rel2_exploratory --lab-root . --out docs/validation

Written after the verdict was known, on test rows already scored. It is not preregistered, has no
rule and changes no verdict. It repeats the primary contrast with weaker baselines, with the split,
folds, penalty grids, readout and bootstrap seed of the frozen analysis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from biprism import rel2_analysis as frozen
from biprism.core.analysis import pick_l2
from biprism.core.metrics import auroc, brier
from biprism.core.models import LogisticRidge, oof_predict
from biprism.rel1_run import N_ITEMS, SHARD_SIZE
from biprism.rel2_analysis_run import load_records
from biprism.rel2_run import RUN_DIR


def explore(data: dict, resamples: int = frozen.RESAMPLES) -> dict:
    part = frozen.split_parts(data["groups"])
    dev, test = part == "dev", part == "test"
    y, groups = data["y"], data["groups"]
    folds = (5, frozen.FOLD_SEED)
    question = data["B"][:, -1:]
    bases = {
        "output": np.hstack([data["output"], question]),
        "output_sampling": np.hstack([data["output"], data["sampling"], question]),
        "output_ptrue": np.hstack([data["output"], data["ptrue"], question]),
        "output_sampling_ptrue": data["B"],
    }
    x = data["S"]
    l2 = pick_l2(x[dev], y[dev], groups[dev], *folds, frozen.STATE_GRID)[0]
    z = frozen._logit(LogisticRidge(l2).fit(x[dev], y[dev]).predict_proba(x))
    z[dev] = frozen._logit(oof_predict(x[dev], y[dev], groups[dev], l2, *folds))
    losses, out = {}, {}
    for name, base in bases.items():
        penalty = pick_l2(base[dev], y[dev], groups[dev], *folds, frozen.BASE_GRID)[0]
        pair = []
        for features in (base, np.hstack([base, z])):
            pair.append(LogisticRidge(penalty).fit(features[dev], y[dev]).predict_proba(features))
        before, after = (p[test] for p in pair)
        losses[name] = (before - y[test]) ** 2 - (after - y[test]) ** 2
        out[name] = {
            "brier_without_state": brier(y[test], before),
            "brier_with_state": brier(y[test], after),
            "auroc_without_state": auroc(y[test], before),
            "auroc_with_state": auroc(y[test], after),
            "gain": float(losses[name].mean()),
        }
    labels, inverse = np.unique(groups[test], return_inverse=True)
    size = np.bincount(inverse)
    totals = {name: np.bincount(inverse, weights=loss) for name, loss in losses.items()}
    rng = np.random.default_rng(frozen.BOOT_SEED)
    draws = [rng.integers(0, len(labels), len(labels)) for _ in range(resamples)]
    for name, total in totals.items():
        values = np.array([total[d].sum() / size[d].sum() for d in draws])
        out[name]["gain_ci95"] = frozen._ci(values)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    folders = [args.lab_root / RUN_DIR / f"shard-{i}" for i in range(N_ITEMS // SHARD_SIZE)]
    records = [r for f in folders for r in load_records(f)]
    states = np.concatenate([np.load(f / "states.npy") for f in folders])
    result = {
        "study": "PRE-REL-002",
        "status": "EXPLORATORY; post hoc; not preregistered; changes no verdict",
        "contrast": "Brier gain of the layer-18 question state over each baseline, test rows",
        "note": "Every baseline also has the question length",
        "baselines": explore(frozen.build(records, states)),
    }
    text = json.dumps(result, indent=2) + "\n"
    (args.out / "pre-rel-002-exploratory.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
