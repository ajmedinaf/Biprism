import numpy as np

from biprism.final_eval import evaluate_heldout

FROZEN = {"l2_internal": 100.0, "l2_text": 10.0, "l2_out": 1.0, "l2_question_state": 100.0}


def _split(n, effect, seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n).astype(float)
    internal = rng.normal(size=(n, 20))
    internal[:, 0] += effect * (2 * y - 1)
    docs = [f"filler text {i % 7} item" for i in range(n)]
    return {
        "y": y,
        "groups": np.arange(n) // 6,
        "output": rng.normal(size=(n, 5)),
        "meta": rng.normal(size=(n, 2)),
        "internal": internal,
        "docs": docs,
        "question_state": rng.normal(size=(n, 8)),
    }


def test_real_effect_is_supported():
    res = evaluate_heldout(_split(400, 2.0, 1), _split(300, 2.0, 2), FROZEN, 0.01, resamples=300)
    assert res["decision"] == "supported"
    assert res["primary_contrast_output_minus_fused_brier"]["ci_low"] > 0.01
    assert res["control_contrasts"]["random_features"]["ci_low"] <= 0


def test_null_is_not_supported():
    res = evaluate_heldout(_split(400, 0.0, 3), _split(300, 0.0, 4), FROZEN, 0.01, resamples=300)
    assert res["decision"] != "supported"
    assert res["table"]["prior"]["auroc"] is None


def test_outputs_complete_and_deterministic():
    a = evaluate_heldout(_split(200, 1.0, 5), _split(150, 1.0, 6), FROZEN, 0.01, resamples=100)
    b = evaluate_heldout(_split(200, 1.0, 5), _split(150, 1.0, 6), FROZEN, 0.01, resamples=100)
    assert a == b
    assert {"output", "fused", "control_fused_shuffled_labels", "text_only"} <= set(a["table"])
    assert "output_plus_question_state_minus_fused" in a["secondary_contrasts"]


def test_small_class_gives_inconclusive_but_reports_numbers():
    test = _split(150, 2.0, 7)  # about 75 per class, below n_min
    res = evaluate_heldout(_split(400, 2.0, 1), test, FROZEN, 0.01, resamples=100)
    assert res["decision"] == "inconclusive"
    assert "N_min failed" in res["decision_reason"]
    assert res["validity"]["failures"] and res["table"]["fused"]["brier"] > 0
    assert "primary_contrast_output_minus_fused_brier" in res


def test_too_many_ambiguous_gives_inconclusive():
    test = _split(300, 2.0, 2)
    test["excluded_ambiguous"] = 60  # 60 of 360 judged rows, above 5%
    res = evaluate_heldout(_split(400, 2.0, 1), test, FROZEN, 0.01, resamples=100)
    assert res["decision"] == "inconclusive"
    assert "A_max failed" in res["decision_reason"]
    assert abs(res["validity"]["ambiguous_share"] - 60 / 360) < 1e-12


def test_validity_met_keeps_the_supported_decision():
    test = _split(300, 2.0, 2)
    test["excluded_ambiguous"] = 5
    res = evaluate_heldout(_split(400, 2.0, 1), test, FROZEN, 0.01, resamples=300)
    assert res["validity"]["failures"] == []
    assert res["decision"] == "supported"
    assert res["decision_reason"].startswith("supported: primary lower bound")


def test_sensitivity_analysis_is_reported_and_does_not_change_the_decision():
    dev, test = _split(400, 2.0, 1), _split(300, 2.0, 2)
    plain = evaluate_heldout(dev, test, FROZEN, 0.01, resamples=200)
    sens = _split(340, 2.0, 8)  # the same kind of rows plus ambiguous ones counted incorrect
    with_sens = evaluate_heldout(dev, test, FROZEN, 0.01, resamples=200, test_sens=sens)
    block = with_sens["sensitivity_ambiguous_as_incorrect"]
    assert block["n_rows"] == 340
    assert {"estimate", "ci_low", "ci_high"} <= set(block["contrast_output_minus_fused_brier"])
    assert plain["sensitivity_ambiguous_as_incorrect"] is None
    assert plain["decision"] == with_sens["decision"]
    assert (
        plain["primary_contrast_output_minus_fused_brier"]
        == (with_sens["primary_contrast_output_minus_fused_brier"])
    )


def test_metadata_control_is_in_the_rule():
    res = evaluate_heldout(_split(400, 2.0, 1), _split(300, 2.0, 2), FROZEN, 0.01, resamples=100)
    assert "metadata_only" in res["control_contrasts"]
    assert "control_fused_metadata" in res["table"]
    assert "output_plus_text_minus_fused" in res["secondary_contrasts"]
    assert res["decision_rule"].startswith("inconclusive if N_min or A_max fails")


def test_decision_reason_names_the_blocking_control():
    from biprism.final_eval import decide

    primary = {"estimate": 0.03, "ci_low": 0.012, "ci_high": 0.06}
    controls = {
        "shuffled_labels": {"ci_low": -0.007},
        "random_features": {"ci_low": 0.00005},
        "metadata_only": {"ci_low": -0.0008},
    }
    decision, reason = decide(primary, controls, 0.01, [])
    assert decision == "inconclusive"
    assert "control random_features has lower bound 0.00005 above 0" in reason
    assert "shuffled_labels" not in reason and "metadata_only" not in reason
    assert "primary lower bound" not in reason  # the primary bound exceeds the threshold


def test_decision_reason_when_primary_is_too_small_or_validity_fails():
    from biprism.final_eval import decide

    controls = {"random_features": {"ci_low": -0.001}}
    small = {"estimate": 0.004, "ci_low": 0.001, "ci_high": 0.008}
    decision, reason = decide(small, controls, 0.01, [])
    assert decision == "not_supported_or_inconclusive"
    assert "does not exceed the smallest useful gain" in reason
    decision, reason = decide(small, controls, 0.01, ["N_min failed: smallest class has 5 < 100"])
    assert decision == "inconclusive" and reason.startswith("N_min failed")
