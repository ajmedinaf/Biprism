"""Exploratory key-letter erasure curves (INLP and LEACE) on saved residuals. CPU only.

PRE-MIS-005 allowed one projection and its gate failed: a refitted probe still read the key letter.
This module asks what happens when erasure continues. It is exploratory and changes no verdict.

* INLP (Ravfogel et al., 2020): fit a 4-class probe on development rows, remove the span of its
  centred weights (at most three directions), refit, repeat.
* LEACE (Belrose et al., 2023): the closed-form least-squares eraser, fitted on development rows.
* Random control: the same number of random directions, removed in the same way.

After each step a new probe is fitted on development rows and read on held-out rows, and the outcome
model M1 (output-side features plus the erased residual) is compared with M0 by Brier score.

    python -m biprism.key_erasure --run-dir experiments/Runs/mis5-stage2 --out <new.json> \
        --split-seed 20261223 --boot-seed 20261224
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from biprism.mis5_stage2 import (
    C_GRID,
    CV_FOLDS,
    MAX_RANK,
    cluster_bootstrap_gain,
    key_subspace,
    project_out,
    split_groups,
)

STOP_ACCURACY = 0.30  # upper edge of the PRE-MIS-005 gate
CONTROL_SEED = 7


def leace_eraser(x: np.ndarray, z: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Fit LEACE on rows ``x`` for the class index ``z`` and return the erasing map.

    r(x) = x - W+ P W (x - mean), with W the whitening map of cov(x) and P the projector on the
    column space of W cov(x, z). On the fitting rows every class then has the same mean.
    """
    mean = x.mean(axis=0)
    centred = x - mean
    onehot = np.eye(int(z.max()) + 1)[z]
    cross = centred.T @ (onehot - onehot.mean(axis=0)) / len(x)
    _, s, vt = np.linalg.svd(centred / np.sqrt(len(x)), full_matrices=False)
    keep = s > s[0] * 1e-6
    s, vt = s[keep], vt[keep]
    u, su, _ = np.linalg.svd((vt @ cross) / s[:, None], full_matrices=False)
    u = u[:, su > su[0] * 1e-6]
    left = (vt.T * s) @ u  # W+ U
    right = (vt.T / s) @ u  # W U
    return lambda new: new - ((new - mean) @ right) @ left.T


def _fit(x: np.ndarray, y: np.ndarray, c: float):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=c, max_iter=2000).fit(x, y)


def _standardise(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale = np.where(scale > 1e-9 * max(1.0, scale.max()), scale, np.inf)  # erased columns stay out
    return [(a - mean) / scale for a in (train, *others)]


def _reduce(train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Rotate to the row space of ``train``. An L2 logistic fit is unchanged by this rotation."""
    _, s, vt = np.linalg.svd(train, full_matrices=False)
    basis = vt[s > s[0] * 1e-10].T
    return basis, [a @ basis for a in (train, *others)]


def fit_cv(x_dev, y_dev, g_dev, x_held, multiclass: bool):
    """Choose C by grouped folds on development rows; return the fit, C and held-out output."""
    from joblib import Parallel, delayed
    from sklearn.model_selection import GroupKFold

    folds = list(GroupKFold(min(CV_FOLDS, len(np.unique(g_dev)))).split(x_dev, y_dev, g_dev))

    def one_fold(tr, te):
        a, b = _standardise(x_dev[tr], x_dev[te])
        _, (a, b) = _reduce(a, b)
        row = []
        for c in C_GRID:
            model = _fit(a, y_dev[tr], c)
            if multiclass:
                row.append(float(np.mean(model.predict(b) == y_dev[te])))
            else:
                row.append(-float(np.mean((model.predict_proba(b)[:, 1] - y_dev[te]) ** 2)))
        return row

    table = np.mean(
        Parallel(n_jobs=-1, prefer="threads")(delayed(one_fold)(tr, te) for tr, te in folds), axis=0
    )
    c = C_GRID[int(np.argmax(table))]  # ties go to the smaller C
    a, b = _standardise(x_dev, x_held)
    basis, (a, b) = _reduce(a, b)
    model = _fit(a, y_dev, c)
    held = model.predict(b) if multiclass else model.predict_proba(b)[:, 1]
    return model, basis, c, held


def erasure_curve(
    arrays: dict, split_seed: int, boot_seed: int, max_steps: int, stride: int
) -> dict:
    """INLP, LEACE and random-control results on the eligible rows of one run."""
    x = arrays["x_instructed"].astype(np.float64)
    m0, key = arrays["m0"], arrays["key"]
    y, groups = arrays["wrong"].astype(float), arrays["groups"]
    held = split_groups(groups, seed=split_seed)
    dev = ~held
    m0 = m0[:, m0[dev].std(axis=0) > 0]
    p0 = fit_cv(m0[dev], y[dev], groups[dev], m0[held], multiclass=False)[3]

    def outcome(z: np.ndarray) -> dict:
        features = np.hstack([m0, z])
        _, _, c, p = fit_cv(features[dev], y[dev], groups[dev], features[held], multiclass=False)
        gain, lo, hi = cluster_bootstrap_gain(y[held], p0, p, groups[held], seed=boot_seed)
        return {"gain": gain, "ci95": [lo, hi], "C_outcome": c}

    def probe(z: np.ndarray):
        model, basis, c, pred = fit_cv(z[dev], key[dev], groups[dev], z[held], multiclass=True)
        scale = z[dev].std(axis=0)
        scale = np.where(scale > 1e-9 * max(1.0, scale.max()), scale, np.inf)
        weights = (model.coef_ @ basis.T) / scale[None, :]
        return float(np.mean(pred == key[held])), weights, c

    rng = np.random.default_rng(CONTROL_SEED)
    inlp, control = [], []
    removed = np.zeros((x.shape[1], 0))
    z = x
    for step in range(max_steps + 1):
        accuracy, weights, c = probe(z)
        stop = accuracy <= STOP_ACCURACY or step == max_steps
        if step % stride == 0 or step <= 3 or stop:
            point = {"step": step, "removed": int(removed.shape[1]), "key_accuracy": accuracy}
            inlp.append({**point, "C_key": c, **outcome(z)})
            q = np.linalg.qr(rng.normal(size=(x.shape[1], max(1, removed.shape[1]))))[0]
            zr = project_out(x, q[:, : removed.shape[1]])
            control.append(
                {"removed": point["removed"], "key_accuracy": probe(zr)[0], **outcome(zr)}
            )
            print(json.dumps(inlp[-1]), flush=True)
        if stop:
            break
        new = key_subspace(weights)[:, :MAX_RANK]
        removed = np.linalg.qr(np.hstack([removed, new]))[0]
        z = project_out(x, removed)

    erased = leace_eraser(x[dev], key[dev])(x)
    accuracy, _, c = probe(erased)
    majority = np.bincount(key[dev]).argmax()
    return {
        "status": "EXPLORATORY; not preregistered; changes no verdict",
        "eligible_rows": int(len(y)),
        "development_rows": int(dev.sum()),
        "heldout_rows": int(held.sum()),
        "heldout_groups": int(len(np.unique(groups[held]))),
        "chance": 0.25,
        "majority_class_accuracy": float(np.mean(key[held] == majority)),
        "stop_accuracy": STOP_ACCURACY,
        "brier_M0": float(np.mean((p0 - y[held]) ** 2)),
        "inlp": inlp,
        "random_control": control,
        "leace": {"key_accuracy": accuracy, "C_key": c, **outcome(erased)},
    }


def main(argv: list[str] | None = None) -> int:
    from biprism.mis7_second_model import load_run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--split-seed", required=True, type=int)
    parser.add_argument("--boot-seed", required=True, type=int)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    _, arrays = load_run(args.run_dir)
    result = erasure_curve(arrays, args.split_seed, args.boot_seed, args.max_steps, args.stride)
    result["source_run"] = args.run_dir.as_posix()
    result["activations_sha256"] = hashlib.sha256(
        (args.run_dir / "activations" / "B.npy").read_bytes()
    ).hexdigest()
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
