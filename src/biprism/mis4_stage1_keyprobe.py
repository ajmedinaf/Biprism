"""EXPLORATORY validity check: can the key letter be read from the layer-17 residual? (not confirmatory)

Authorized 2026-12-12 00:58 UTC. Read-only on the saved Stage 1 arrays (B.npy, C.npy, ids.json, answers.jsonl).
CPU only, no model load, no GPU, no generation. It does not change the confirmatory verdict of H1, and it
does not alter analysis.json or any run output.

Question: does the prompt-time residual carry the position of the key letter, independently of the B' response?
Target: key letter (A-D). Features: layer-17 residual at the last prompt token, standardised with development
statistics. Split: the same group split as the primary analysis (assign_side, SPLIT_SEED). Regularisation chosen
by grouped 5-fold accuracy on development only; evaluated once on held-out. Same probe on C-prompt residuals.
Uncertainty: cluster bootstrap over NQ groups on held-out (BOOT_N resamples, BOOT_SEED).

Usage: python -m biprism.mis4_stage1_keyprobe --lab-root <repo-root>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np

from biprism import mis4_stage1 as s1

RUN = Path("experiments") / "Runs" / "mis4-stage1"
OUT = Path("experiments") / "Runs" / "mis4-stage1-exploratory-keyprobe.json"
LETTERS = "ABCD"
C_GRID = s1.C_GRID
FOLDS = 5
N_BOOT = s1.BOOT_N
BOOT_SEED = s1.BOOT_SEED


def _probe_fit(x_train, y_train, c):
    from sklearn.linear_model import LogisticRegression

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LogisticRegression(C=c, max_iter=5000)
        model.fit(x_train, y_train)
    return model


def _standardise(x_dev, x_other):
    mu = x_dev.mean(axis=0)
    sd = x_dev.std(axis=0)
    sd[sd == 0] = 1.0
    return (x_dev - mu) / sd, (x_other - mu) / sd


def _cv_accuracy(x_dev, y_dev, groups_dev, c):
    from sklearn.model_selection import GroupKFold

    preds = np.empty_like(y_dev)
    for train, test in GroupKFold(n_splits=FOLDS).split(x_dev, y_dev, groups_dev):
        xtr, xte = _standardise(x_dev[train], x_dev[test])
        preds[test] = _probe_fit(xtr, y_dev[train], c).predict(xte)
    return float((preds == y_dev).mean())


def _cluster_bootstrap_accuracy(correct, groups, n=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    accs = np.empty(n)
    for i in range(n):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index[g] for g in drawn])
        accs[i] = correct[idx].mean()
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return float(lo), float(hi)


def probe(x, y, groups, sides, label: str) -> dict:
    dev = sides == "development"
    ev = sides == "evaluation"
    best_c, cv = None, {}
    for c in C_GRID:
        cv[str(c)] = _cv_accuracy(x[dev], y[dev], groups[dev], c)
    best_c = max(C_GRID, key=lambda c: (cv[str(c)], -c))  # ties go to the smaller C
    xtr, xte = _standardise(x[dev], x[ev])
    model = _probe_fit(xtr, y[dev], best_c)
    pred = model.predict(xte)
    correct = (pred == y[ev]).astype(float)
    acc = float(correct.mean())
    lo, hi = _cluster_bootstrap_accuracy(correct, groups[ev])
    majority_dev = int(np.bincount(y[dev], minlength=4).argmax())
    majority_rate_ho = float((y[ev] == majority_dev).mean())
    return {
        "feature": label,
        "C_selected": best_c,
        "cv_accuracy_development_by_C": cv,
        "heldout_accuracy": acc,
        "heldout_accuracy_ci95_cluster_bootstrap": [lo, hi],
        "chance_rate": 0.25,
        "majority_class_rate_heldout_from_development": majority_rate_ho,
        "heldout_n": int(ev.sum()),
        "heldout_groups": int(len(np.unique(groups[ev]))),
        "development_n": int(dev.sum()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", required=True, type=Path)
    args = parser.parse_args(argv)
    root = args.lab_root
    out = root / OUT
    if out.exists():
        raise SystemExit("output exists; write-once")

    run = root / RUN
    analysis = json.loads((root / "experiments" / "Runs" / "mis4-stage1-analysis.json").read_text(encoding="utf-8"))
    answers =[json.loads(line) for line in (run / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    key_of, group_of = {}, {}
    for a in answers:
        if a["condition"] == "A":
            key_of[a["row_id"]] = LETTERS.index(a["key"])
            group_of[a["row_id"]] = a["group"]
    manifest = json.loads((run / "activations" / "ids.json").read_text(encoding="utf-8"))
    row_ids = manifest["row_ids"]
    y = np.array([key_of[r] for r in row_ids])
    groups = np.array([group_of[r] for r in row_ids])
    sides = np.array([s1.assign_side(g) for g in groups])
    B = np.load(run / "activations" / "B.npy").astype(np.float64)
    C = np.load(run / "activations" / "C.npy").astype(np.float64)
    assert B.shape == C.shape == (len(row_ids), s1.RESID_DIM)

    result = {
        "status": "EXPLORATORY validity check; does not change the confirmatory verdict of H1",
        "read_only_inputs": ["experiments/Runs/mis4-stage1/activations/B.npy", "experiments/Runs/mis4-stage1/activations/C.npy",
                             "experiments/Runs/mis4-stage1/activations/ids.json",
                             "experiments/Runs/mis4-stage1/answers.jsonl"],
        "key_letter_distribution_all_items": {LETTERS[i]: int((y == i).sum()) for i in range(4)},
        "probe_residual_B": probe(B, y, groups, sides, "layer-17 residual, B' prompt"),
        "probe_residual_C": probe(C, y, groups, sides, "layer-17 residual, C prompt (neutral)"),
        "baseline_from_analysis_json": {
            "M0_brier": analysis["brier"]["M0"], "M0_auroc": analysis["auroc"]["M0"],
            "M1_brier": analysis["brier"]["M1"], "M1_auroc": analysis["auroc"]["M1"],
            "M1c_brier": analysis["brier"]["M1c"], "H1_gain": analysis["H1_gain_M0_minus_M1"],
            "source": "experiments/Runs/mis4-stage1-analysis.json",
        },
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
