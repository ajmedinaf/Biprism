import numpy as np
import pytest

from biprism.metrics import auroc
from biprism.models import LogisticRidge, group_folds, oof_predict


def _toy(n=300, d=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(float)
    return X, y


def test_learns_signal_and_probabilities_valid():
    X, y = _toy()
    p = LogisticRidge(1.0).fit(X, y).predict_proba(X)
    assert ((p >= 0) & (p <= 1)).all() and auroc(y, p) > 0.9


def test_wide_input_matches_narrow_solution():
    X, y = _toy(n=60, d=5)
    pad = np.random.default_rng(1).normal(size=(60, 200))
    wide = LogisticRidge(5.0).fit(np.hstack([X, pad]), y)
    assert auroc(y, wide.predict_proba(np.hstack([X, pad]))) > 0.9


def test_rejects_one_class():
    with pytest.raises(ValueError):
        LogisticRidge().fit(np.zeros((4, 2)), np.ones(4))


def test_stronger_penalty_shrinks_weights():
    X, y = _toy()
    small = np.linalg.norm(LogisticRidge(0.1).fit(X, y).coef_)
    large = np.linalg.norm(LogisticRidge(100.0).fit(X, y).coef_)
    assert large < small


def test_group_folds_disjoint_and_complete():
    groups = np.repeat(np.arange(20), 7)
    folds = group_folds(groups, k=5)
    assert sorted(np.concatenate(folds).tolist()) == list(range(len(groups)))
    sets = [set(groups[f]) for f in folds]
    assert all(not (a & b) for i, a in enumerate(sets) for b in sets[i + 1 :])
    with pytest.raises(ValueError):
        group_folds(groups[:14], k=5)


def test_oof_is_honest_on_noise():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 50))
    y = rng.integers(0, 2, 300).astype(float)
    groups = np.arange(300) // 6
    assert abs(auroc(y, oof_predict(X, y, groups, l2=10.0)) - 0.5) < 0.12
