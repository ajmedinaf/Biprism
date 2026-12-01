import numpy as np

from biprism.analysis import run_ladder


def _data(effect, n=400, d=40, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.arange(n) // 8
    y = rng.integers(0, 2, n).astype(float)
    output = rng.normal(size=(n, 5)) + 0.3 * y[:, None]
    meta = rng.normal(size=(n, 2))
    internal = rng.normal(size=(n, d))
    internal[:, 0] += effect * (2 * y - 1)
    return y, groups, meta, output, internal


def test_known_effect_is_detected():
    y, g, m, o, i = _data(effect=1.5)
    res = run_ladder(y, g, m, o, i, resamples=300)
    assert res["contrast_output_minus_fused_brier"]["ci_low"] > 0
    assert res["table"]["internal"]["auroc"] > 0.7


def test_null_case_is_not_claimed():
    y, g, m, o, i = _data(effect=0.0, seed=1)
    res = run_ladder(y, g, m, o, i, resamples=300)
    c = res["contrast_output_minus_fused_brier"]
    assert c["ci_low"] <= 0 <= c["ci_high"] or c["ci_low"] < 0.005
    assert abs(res["table"]["control_shuffled_labels"]["auroc"] - 0.5) < 0.12


def test_random_feature_control_does_not_win():
    y, g, m, o, i = _data(effect=0.0, seed=2)
    res = run_ladder(y, g, m, o, i, resamples=300)
    assert res["contrast_output_minus_random_fused_brier"]["ci_low"] <= 0.005
