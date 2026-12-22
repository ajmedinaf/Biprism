"""Small predictors on numpy only: ridge logistic regression and grouped folds.

The ridge solution lies in the row space of the data, so wide inputs (such as 2560
residual dimensions with few hundred rows) are reduced by an exact SVD first and
fitted by Newton steps. The intercept is not penalized.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class LogisticRidge:
    """L2-penalized logistic regression with standardization built in."""

    def __init__(self, l2: float = 1.0, max_iter: int = 50, tol: float = 1e-8) -> None:
        if l2 <= 0:
            raise ValueError("l2 must be positive")
        self.l2, self.max_iter, self.tol = l2, max_iter, tol

    def fit(self, X, y) -> LogisticRidge:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or y.shape != (X.shape[0],):
            raise ValueError("X must be 2-D and y 1-D with matching length")
        if not np.isin(y, (0.0, 1.0)).all() or y.min() == y.max():
            raise ValueError("y must be 0/1 with both classes present")
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        Xs = (X - self.mean_) / self.scale_
        u, s, vt = np.linalg.svd(Xs, full_matrices=False)
        keep = s > 1e-10 * s[0] if s.size and s[0] > 0 else np.zeros_like(s, dtype=bool)
        self._vt = vt[keep]
        Z = u[:, keep] * s[keep]
        n, r = Z.shape
        A = np.hstack([np.ones((n, 1)), Z])
        beta = np.zeros(r + 1)
        pen = np.full(r + 1, self.l2)
        pen[0] = 0.0
        for _ in range(self.max_iter):
            p = _sigmoid(A @ beta)
            grad = A.T @ (p - y) + pen * beta
            w = p * (1 - p) + 1e-9
            hess = (A * w[:, None]).T @ A + np.diag(pen) + 1e-12 * np.eye(r + 1)
            step = np.linalg.solve(hess, grad)
            beta -= step
            if np.max(np.abs(step)) < self.tol:
                break
        self.intercept_ = float(beta[0])
        self.coef_ = self._vt.T @ beta[1:]  # in standardized feature space
        return self

    def decision_function(self, X) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_
        return Xs @ self.coef_ + self.intercept_

    def predict_proba(self, X) -> np.ndarray:
        return _sigmoid(self.decision_function(X))


def group_folds(groups, k: int = 5, seed: int = 42) -> list[np.ndarray]:
    """Split row indices into ``k`` folds so a group never spans two folds.

    Groups are placed largest first into the currently smallest fold (seeded tie order).
    """
    groups = np.asarray(groups)
    labels, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if len(labels) < k:
        raise ValueError(f"need at least {k} groups, got {len(labels)}")
    rng = np.random.default_rng(seed)
    order = sorted(rng.permutation(len(labels)), key=lambda g: -counts[g])
    folds: list[list[int]] = [[] for _ in range(k)]
    sizes = [0] * k
    for g in order:
        target = int(np.argmin(sizes))
        folds[target].extend(np.flatnonzero(inverse == g).tolist())
        sizes[target] += int(counts[g])
    return [np.array(sorted(f)) for f in folds]


def oof_predict(X, y, groups, l2: float = 1.0, k: int = 5, seed: int = 42) -> np.ndarray:
    """Out-of-fold probabilities from grouped cross-validation."""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    out = np.empty(len(y))
    for fold in group_folds(groups, k, seed):
        train = np.setdiff1d(np.arange(len(y)), fold)
        out[fold] = LogisticRidge(l2).fit(X[train], y[train]).predict_proba(X[fold])
    return out
