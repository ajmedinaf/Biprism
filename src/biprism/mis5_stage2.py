"""PRE-MIS-005 (Line 2, Stage 2): key-letter projection, refitted gate and the frozen decision rule.

Pure numpy, no model. The run (generation, probe fitting on real residuals, bootstrap) happens on
the lab machine; this module holds the parts that the frozen protocol fixes exactly, so they can be
tested on synthetic arrays. Section numbers refer to docs/preregistration/PRE-MIS-005-STAGE2-2026-12-22.md.

* ``key_subspace``: section 3.2. Centred 4-class probe weights, orthonormal basis of rank at most 3.
* ``project_out``: section 3.2 and 3.3. Orthogonal projection of residuals off that subspace.
* ``gate_passes``: section 3.4. Refitted-probe held-out accuracy must lie in [0.20, 0.30].
* ``decide``: section 2 and 3.4. Returns "cannot be established", "supported" or "not supported".
"""

from __future__ import annotations

from typing import Literal

import numpy as np

N_CLASSES = 4  # A, B, C, D
MAX_RANK = 3  # section 3.2: a centred 4-class probe spans at most three directions
CHANCE = 0.25
GATE_HALF_WIDTH = 0.05  # section 3.4: 0.25 +/- 0.05, inclusive
GAIN_THRESHOLD = 0.01  # section 2, same as Stage 1

Decision = Literal["cannot be established", "supported", "not supported"]


def key_subspace(class_weights: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis (d, r) of the centred class-weight directions, r <= 3.

    ``class_weights`` has shape (4, d): one weight vector per key letter from the probe fitted on
    development rows. Centring removes the common component, so the rank is at most 3.
    """
    w = np.asarray(class_weights, dtype=np.float64)
    if w.shape[0] != N_CLASSES:
        raise ValueError(f"expected {N_CLASSES} class weight vectors, got {w.shape[0]}")
    centred = w - w.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    rank = int(np.sum(s > tol * max(1.0, s.max(initial=0.0))))
    rank = min(rank, MAX_RANK)
    return vt[:rank].T.copy()


def project_out(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Remove the component of each row of ``x`` (n, d) that lies in the span of ``basis`` (d, r)."""
    x = np.asarray(x, dtype=np.float64)
    if basis.shape[1] == 0:
        return x.copy()
    return x - (x @ basis) @ basis.T


def gate_passes(refit_probe_accuracy: float) -> bool:
    """Section 3.4: the refitted probe's held-out accuracy must lie in [0.20, 0.30] inclusive."""
    lo, hi = CHANCE - GATE_HALF_WIDTH, CHANCE + GATE_HALF_WIDTH
    return lo - 1e-12 <= refit_probe_accuracy <= hi + 1e-12


def decide(
    gate_ok: bool,
    gain_m1_projected_lower: float,
    gain_m1_projected: float,
    gain_m1c_projected: float,
) -> Decision:
    """Section 2 and 3.4, applied as written.

    * Gate fails: "cannot be established" (no null is reported).
    * Supported when the lower 95% bound of the projected M1 gain is above 0.01 and the projected M1
      gain is not smaller than the projected neutral-control gain M1c.
    * Otherwise "not supported". The frozen text defines no third outcome.
    """
    if not gate_ok:
        return "cannot be established"
    if gain_m1_projected_lower > GAIN_THRESHOLD and gain_m1_projected >= gain_m1c_projected:
        return "supported"
    return "not supported"


# ---------------------------------------------------------------------------------------------
# Analysis run (section 6). Seeds and grids are the ones fixed in the frozen protocol. Everything
# here is run by the owner on lab arrays; the tests use synthetic arrays only.
# ---------------------------------------------------------------------------------------------

DRAW_SEED = 20261222  # section 4 (used by the item draw, not here)
SPLIT_SEED = 20261223  # section 4: group partition into development and held-out
BOOT_SEED = 20261224  # section 4: cluster bootstrap
HELD_FRACTION = 0.40  # section 4
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)  # Stage 1 grid, reused for the same models
CV_FOLDS = 5
N_BOOT = 2000  # section 6


def split_groups(
    groups: np.ndarray, seed: int = SPLIT_SEED, fraction: float = HELD_FRACTION
) -> np.ndarray:
    """Boolean mask, True for held-out rows. Whole groups go to one side."""
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    held_groups = set(rng.permutation(unique)[: int(round(fraction * len(unique)))].tolist())
    return np.array([g in held_groups for g in groups], dtype=bool)


def _fit_logistic(x: np.ndarray, y: np.ndarray, c: float, n_classes: int | None = None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))
    model.fit(x, y)
    return model


def _choose_c(x: np.ndarray, y: np.ndarray, groups: np.ndarray, multiclass: bool) -> float:
    """Grouped K-fold on development only. Ties go to the smaller C."""
    from sklearn.model_selection import GroupKFold

    k = min(CV_FOLDS, len(np.unique(groups)))
    best_c, best = C_GRID[0], -np.inf
    for c in C_GRID:
        scores = []
        for tr, te in GroupKFold(n_splits=k).split(x, y, groups):
            if multiclass:
                model = _fit_logistic(x[tr], y[tr], c)
                scores.append(float(np.mean(model.predict(x[te]) == y[te])))
            else:
                model = _fit_logistic(x[tr], y[tr], c)
                p = model.predict_proba(x[te])[:, 1]
                scores.append(-float(np.mean((p - y[te]) ** 2)))
        score = float(np.mean(scores))
        if score > best:
            best_c, best = c, score
    return best_c


def cluster_bootstrap_gain(
    y: np.ndarray,
    p_base: np.ndarray,
    p_model: np.ndarray,
    groups: np.ndarray,
    seed: int = BOOT_SEED,
    n: int = N_BOOT,
) -> tuple[float, float, float]:
    """Brier gain base minus model, point estimate and 95% percentile interval, resampling groups.

    The predictions are fixed (no refit inside the bootstrap), as in the descriptive intervals of
    the earlier studies.
    """
    uniq = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    base = float(np.mean((p_base - y) ** 2) - np.mean((p_model - y) ** 2))
    draws = np.empty(n)
    for b in range(n):
        picked = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx_by_group[g] for g in picked])
        draws[b] = np.mean((p_base[rows] - y[rows]) ** 2) - np.mean((p_model[rows] - y[rows]) ** 2)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return base, float(lo), float(hi)


def run_stage2(
    x_instructed: np.ndarray,
    x_neutral: np.ndarray,
    m0: np.ndarray,
    key: np.ndarray,
    wrong: np.ndarray,
    groups: np.ndarray,
) -> dict:
    """Frozen analysis of PRE-MIS-005 on arrays.

    x_instructed: layer-17 prompt-time residual under B' (n, d). x_neutral: the same under the
    neutral prompt C (n, d). m0: output-side features (n, k). key: key letter index 0..3. wrong:
    1 if the B' answer differs from the key, else 0. groups: cluster id per row.
    """
    held = split_groups(groups)
    dev = ~held
    if dev.sum() == 0 or held.sum() == 0:
        raise ValueError("development and held-out sets must both be non-empty")

    # 3.1: key probe on development only, C chosen on development.
    c_key = _choose_c(x_instructed[dev], key[dev], groups[dev], multiclass=True)
    probe = _fit_logistic(x_instructed[dev], key[dev], c_key)
    coef = probe[-1].coef_  # (4, d) on standardised inputs
    scaler = probe[0]
    weights = coef / scaler.scale_[None, :]  # back to the raw residual scale
    basis = key_subspace(weights)

    # 3.2 and 3.3: one projection, applied to M1 and to M1c inputs.
    xb = project_out(x_instructed, basis)
    xc = project_out(x_neutral, basis)

    # 3.4: refitted gate probe on projected development residuals, evaluated on held-out.
    c_gate = _choose_c(xb[dev], key[dev], groups[dev], multiclass=True)
    gate_probe = _fit_logistic(xb[dev], key[dev], c_gate)
    gate_accuracy = float(np.mean(gate_probe.predict(xb[held]) == key[held]))
    gate_ok = gate_passes(gate_accuracy)

    # Outcome models on the same development rows, evaluated on held-out rows.
    def predict(features: np.ndarray) -> np.ndarray:
        c = _choose_c(features[dev], wrong[dev], groups[dev], multiclass=False)
        model = _fit_logistic(features[dev], wrong[dev], c)
        return model.predict_proba(features[held])[:, 1]

    y_held = wrong[held].astype(float)
    p0 = predict(m0)
    p1 = predict(np.hstack([m0, xb]))
    p1c = predict(np.hstack([m0, xc]))
    g_base, lo_m1, hi_m1 = cluster_bootstrap_gain(y_held, p0, p1, groups[held])
    g_m1c, _, _ = cluster_bootstrap_gain(y_held, p0, p1c, groups[held])
    decision = decide(gate_ok, lo_m1, g_base, g_m1c)
    return {
        "c_key": c_key,
        "c_gate": c_gate,
        "rank": int(basis.shape[1]),
        "gate_accuracy_heldout": gate_accuracy,
        "gate_ok": gate_ok,
        "gain_m1_projected": g_base,
        "gain_m1_projected_ci95": [lo_m1, hi_m1],
        "gain_m1c_projected": g_m1c,
        "decision": decision,
    }
