import numpy as np
import pytest

from biprism.metrics import auroc, brier, ece, paired_group_bootstrap


def test_brier_known():
    assert brier([1, 0], [1.0, 0.0]) == 0
    assert brier([1, 0], [0.5, 0.5]) == 0.25


def test_auroc_known():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 1], [0.5, 0.5]) == 0.5
    assert auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0


def test_auroc_needs_both_classes():
    with pytest.raises(ValueError):
        auroc([1, 1], [0.2, 0.3])


def test_ece_perfect_and_bad():
    assert ece([1, 0], [1.0, 0.0]) == 0
    assert ece([1, 1], [0.0, 0.0]) == 1.0


def test_rejects_bad_probabilities():
    with pytest.raises(ValueError):
        brier([1, 0], [1.2, 0.0])


def _data(n=600, signal=1.0, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    base = np.clip(0.5 + 0.0 * y, 0, 1)
    new = np.clip(0.5 + signal * 0.3 * (2 * y - 1), 0, 1)
    groups = np.arange(n) // 5
    return y, base, new, groups


def test_bootstrap_detects_true_gain():
    y, base, new, groups = _data(signal=1.0)
    out = paired_group_bootstrap(y, base, new, groups, resamples=500)
    assert out["ci_low"] > 0


def test_bootstrap_null_covers_zero():
    y, base, _, groups = _data()
    out = paired_group_bootstrap(y, base, base.copy(), groups, resamples=200)
    assert out["estimate"] == 0 and out["ci_low"] == 0 == out["ci_high"]


def test_bootstrap_is_seeded():
    y, base, new, groups = _data()
    a = paired_group_bootstrap(y, base, new, groups, resamples=100, seed=1)
    b = paired_group_bootstrap(y, base, new, groups, resamples=100, seed=1)
    assert a == b
