"""Selective answering: risk-coverage curve and coverage at a target accuracy. Numpy only.

A score ranks answers from most to least trusted. Coverage at a target accuracy is the largest
share of answers that can be accepted, from the top of the ranking, while the accuracy of the
accepted answers stays at or above the target. Tied scores are accepted or refused together.
"""

from __future__ import annotations

import numpy as np

MIN_ACCEPTED = 10


def _inputs(y, score) -> tuple[np.ndarray, np.ndarray]:
    y, score = np.asarray(y, dtype=float), np.asarray(score, dtype=float)
    if y.shape != score.shape or y.ndim != 1 or y.size == 0:
        raise ValueError("y and score must be non-empty 1-D arrays of equal length")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("y must contain only 0 and 1")
    if not np.isfinite(score).all():
        raise ValueError("scores must be finite")
    return y, score


def _order(score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Descending order and the index of the last row of every tie block."""
    order = np.argsort(-score, kind="stable")
    ranked = score[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    return order, ends


def risk_coverage(y, score) -> list[dict[str, float]]:
    """One point per distinct score: threshold, coverage, accepted rows and accuracy."""
    y, score = _inputs(y, score)
    order, ends = _order(score)
    hits = np.cumsum(y[order])[ends]
    return [
        {
            "threshold": float(score[order][e]),
            "coverage": float((e + 1) / y.size),
            "accepted": int(e + 1),
            "accuracy": float(h / (e + 1)),
        }
        for e, h in zip(ends, hits, strict=True)
    ]


def _coverage(y_ranked, ends, weights, target, min_accepted) -> np.ndarray:
    """Coverage per weight row. ``weights`` is [draws, n] in ranked order (counts of each row)."""
    total = np.cumsum(weights, axis=1)[:, ends]
    hits = np.cumsum(weights * y_ranked, axis=1)[:, ends]
    ok = (hits >= target * total - 1e-9) & (total >= min_accepted)
    best = np.where(ok, total, 0).max(axis=1)
    return best / weights.sum(axis=1)


def coverage_at_accuracy(y, score, target: float = 0.9, min_accepted: int = MIN_ACCEPTED) -> float:
    y, score = _inputs(y, score)
    order, ends = _order(score)
    return float(_coverage(y[order], ends, np.ones((1, y.size)), target, min_accepted)[0])


def threshold_at_accuracy(
    y, score, target: float = 0.9, min_accepted: int = MIN_ACCEPTED
) -> float | None:
    """Lowest score that may be accepted at the target accuracy; None when nothing may be."""
    points = [
        p
        for p in risk_coverage(y, score)
        if p["accuracy"] >= target - 1e-9 and p["accepted"] >= min_accepted
    ]
    return points[-1]["threshold"] if points else None


def group_weights(groups, resamples: int, seed: int) -> np.ndarray:
    """Row counts for a bootstrap that resamples whole groups: ``[resamples, n]``."""
    labels, inverse = np.unique(np.asarray(groups), return_inverse=True)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(labels), (resamples, len(labels)))
    counts = np.zeros((resamples, len(labels)))
    np.add.at(counts, (np.arange(resamples)[:, None], picks), 1.0)
    return counts[:, inverse]


def paired_coverage(
    y,
    base,
    new,
    groups,
    target: float = 0.9,
    resamples: int = 2000,
    seed: int = 42,
    min_accepted: int = MIN_ACCEPTED,
) -> dict[str, float]:
    """Coverage(new) - coverage(base) on the same rows, with a group bootstrap.

    ``gain`` is the mean over resamples (the raw difference is noisier); ``ci_*`` is the 95%
    percentile interval and ``upper_one_sided`` the 95th percentile.
    """
    y, base = _inputs(y, base)
    y, new = _inputs(y, new)
    weights = group_weights(groups, resamples, seed)
    parts = {}
    for name, score in (("base", base), ("new", new)):
        order, ends = _order(score)
        parts[name] = _coverage(y[order], ends, weights[:, order], target, min_accepted)
    diff = parts["new"] - parts["base"]
    return {
        "gain": float(diff.mean()),
        "ci_low": float(np.percentile(diff, 2.5)),
        "ci_high": float(np.percentile(diff, 97.5)),
        "upper_one_sided": float(np.percentile(diff, 95)),
        "base_coverage": float(parts["base"].mean()),
        "new_coverage": float(parts["new"].mean()),
        "raw_gain": coverage_at_accuracy(y, new, target, min_accepted)
        - coverage_at_accuracy(y, base, target, min_accepted),
        "n": int(y.size),
        "n_groups": int(len(np.unique(np.asarray(groups)))),
    }


def wilson_lower(hits: int, n: int, z: float = 1.959963984540054) -> float:
    """Lower end of the 95% Wilson interval for a proportion."""
    if n <= 0:
        return 0.0
    p = hits / n
    centre = p + z * z / (2 * n)
    margin = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre - margin) / (1 + z * z / n))
