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


def test_prior_auroc_is_not_reported_and_repeated_runs_agree_in_sign():
    from biprism.analysis import run_ladder_repeated

    y, g, m, o, i = _data(effect=1.5, n=300)
    res = run_ladder_repeated(y, g, m, o, i, seeds=(1, 2), resamples=100)
    assert res["runs"][0]["table"]["prior"]["auroc"] is None
    assert len(res["contrast_estimates"]) == 2 and res["median_contrast_estimate"] > 0


def test_text_block_is_used_and_reported():
    y, g, m, o, i = _data(effect=0.0, n=300)
    rng = np.random.default_rng(5)
    text = rng.normal(size=(300, 20)) + 0.8 * y[:, None] * (np.arange(20) < 3)
    res = run_ladder(y, g, m, o, i, text=text, resamples=100)
    assert res["output_includes_text_logit"] is True
    assert "text_only" in res["table"]
    assert res["table"]["text_only"]["auroc"] > 0.6
    assert res["table"]["output"]["brier"] < res["table"]["prior"]["brier"]


def test_question_state_block_reported():
    y, g, m, o, i = _data(effect=0.0, n=300)
    rng = np.random.default_rng(9)
    qs = rng.normal(size=(300, 12))
    res = run_ladder(y, g, m, o, i, question_state=qs, resamples=100)
    assert "question_state_only" in res["table"]
    assert res["contrast_question_state_model_minus_fused_brier"] is not None
    assert res["l2_question_state"] is not None


def test_refit_penalties_use_development_rows_only_and_keep_the_fixed_default():
    import numpy as np

    from biprism.analysis import L2_GRID, refit_penalties

    rng = np.random.default_rng(0)
    n = 120
    y = (rng.random(n) < 0.5).astype(float)
    dev = {
        "y": y,
        "groups": np.array([f"g{i % 6}" for i in range(n)]),
        "internal": rng.normal(size=(n, 8)) + y[:, None] * 0.8,
        "question_state": rng.normal(size=(n, 8)),
        "docs": [f"question {i} || answer {'yes' if v else 'no'} {i % 5}" for i, v in enumerate(y)],
    }
    out = refit_penalties(dev)
    assert out["l2_out"] == 1.0
    assert all(out[k] in L2_GRID for k in ("l2_internal", "l2_text", "l2_question_state"))
    assert out == refit_penalties(dev)
