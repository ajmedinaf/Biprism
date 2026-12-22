"""Evaluation metrics and paired grouped bootstrap. Needs numpy only."""

from __future__ import annotations

import numpy as np


def _check(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or y.size == 0:
        raise ValueError("y and p must be non-empty 1-D arrays of equal length")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("y must contain only 0 and 1")
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("p must be finite probabilities in [0, 1]")
    return y, p


def brier(y, p) -> float:
    """Mean squared error between probability and outcome. Lower is better."""
    y, p = _check(y, p)
    return float(np.mean((p - y) ** 2))


def auroc(y, p) -> float:
    """Area under the ROC curve by ranks, with ties averaged."""
    y, p = _check(y, p)
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("auroc needs both classes")
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.empty(p.size)
    start = 0
    while start < p.size:
        stop = start
        while stop + 1 < p.size and sorted_p[stop + 1] == sorted_p[start]:
            stop += 1
        ranks[order[start : stop + 1]] = (start + stop) / 2 + 1
        start = stop + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    y, p = _check(y, p)
    index = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def paired_group_bootstrap(
    y,
    p_base,
    p_new,
    groups,
    metric=brier,
    resamples: int = 10_000,
    seed: int = 42,
    extra_level: float | None = None,
) -> dict[str, float]:
    """Paired difference ``metric(base) - metric(new)`` with a group-level bootstrap.

    Whole groups are resampled with replacement; the same draw is used for both
    predictors. For Brier, a positive difference favors ``p_new``.
    """
    y, p_base = _check(y, p_base)
    _, p_new = _check(y, p_new)
    groups = np.asarray(groups)
    if groups.shape != y.shape:
        raise ValueError("groups must match y")
    labels, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(labels))]
    rng = np.random.default_rng(seed)
    diffs = np.empty(resamples)
    kept = 0
    for _ in range(resamples):
        pick = rng.integers(0, len(labels), len(labels))
        idx = np.concatenate([members[g] for g in pick])
        try:
            diffs[kept] = metric(y[idx], p_base[idx]) - metric(y[idx], p_new[idx])
        except ValueError:
            continue  # resample lost a class; counted below
        kept += 1
    if kept == 0:
        raise ValueError("no valid resamples")
    diffs = diffs[:kept]
    out = {
        "estimate": float(metric(y, p_base) - metric(y, p_new)),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "resamples_used": kept,
        "resamples_requested": resamples,
        "n_groups": len(labels),
    }
    if extra_level is not None:  # two-sided interval at another level, same resamples
        out["extra_level"] = extra_level
        out["ci_low_extra"] = float(np.percentile(diffs, 100 * extra_level / 2))
        out["ci_high_extra"] = float(np.percentile(diffs, 100 * (1 - extra_level / 2)))
    return out
