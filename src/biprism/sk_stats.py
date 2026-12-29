"""PRE-MIS-008: dispersion of the SQ4 contrast and the sample size rule of amendment 1."""

from __future__ import annotations

import math

import numpy as np

from biprism.core.models import LogisticRidge

Z_SUM = 2.802  # 1.960 + 0.842
MARGIN = 0.01  # true gain 0.02 minus threshold 0.01
N_MIN, N_MAX = 1_800, 4_000


def required_items(sigma: float) -> int:
    """n = max(1800, ceil((2.802 sigma / 0.01)^2)), capped at 4000 (amendment 1, section 3)."""
    return min(N_MAX, max(N_MIN, math.ceil((Z_SUM * sigma / MARGIN) ** 2)))


def _cross_fit(X: np.ndarray, y: np.ndarray, items: np.ndarray, l2: float, k: int, seed: int):
    names = np.unique(items)
    order = np.random.default_rng(seed).permutation(len(names))
    fold_of = {names[j]: pos % k for pos, j in enumerate(order)}
    fold = np.array([fold_of[i] for i in items])
    pred = np.empty(len(y))
    for f in range(k):
        train, test = fold != f, fold == f
        pred[test] = LogisticRidge(l2).fit(X[train], y[train]).predict_proba(X[test])
    return pred


def dispersion(
    statistics, r_replay, r_cached, y, items, l2: float = 1.0, k: int = 5, seed: int = 20270100
) -> dict:
    """Item-level SD of the paired Brier difference of M0 and M1.

    The mean of that difference is the effect; it is computed and thrown away, never returned.
    """
    y = np.asarray(y, float)
    items = np.asarray(items)
    M0 = np.column_stack([np.asarray(statistics, float), r_replay])
    M1 = np.column_stack([M0, r_cached])
    diff = (_cross_fit(M0, y, items, l2, k, seed) - y) ** 2
    diff -= (_cross_fit(M1, y, items, l2, k, seed) - y) ** 2
    per_item = np.array([diff[items == i].mean() for i in np.unique(items)])
    if len(per_item) < 2:
        raise ValueError("dispersion needs at least two items")
    sigma = float(per_item.std(ddof=1))
    return {"sigma": sigma, "items": len(per_item), "required_items": required_items(sigma)}
