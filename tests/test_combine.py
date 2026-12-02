import json
import math

import pytest

from biprism.combine import (
    CombineError,
    combine_from_files,
    decide_combined,
    dersimonian_laird,
    fixed_effect,
    se_from_interval,
)

NULL_CONTROLS = {
    n: [(0.0, -0.001, 0.001)] * 3 for n in ("shuffled_labels", "random_features", "metadata_only")
}


def _row(effect, se):
    return (effect, effect - 1.96 * se, effect + 1.96 * se)


def test_se_from_interval_uses_3_92():
    assert se_from_interval(0.0117, 0.06062) == pytest.approx(0.0124796, abs=1e-6)
    with pytest.raises(CombineError):
        se_from_interval(0.1, 0.1)


def test_fixed_effect_matches_hand_calculation_and_heterogeneity():
    fe = fixed_effect([0.02, 0.04], [0.01, 0.01])
    assert fe["estimate"] == pytest.approx(0.03)
    assert fe["se"] == pytest.approx(0.01 / math.sqrt(2))
    assert fe["q"] == pytest.approx(2.0)  # ((0.01/0.01)^2) * 2
    assert fe["i_squared_percent"] == pytest.approx(50.0)
    same = fixed_effect([0.02, 0.02, 0.02], [0.01, 0.02, 0.03])
    assert same["q"] == pytest.approx(0.0) and same["i_squared_percent"] == 0.0
    assert same["q_p_value"] == pytest.approx(1.0)
    q4 = fixed_effect([0.0, 0.0, 0.1], [0.05, 0.05, 0.05])
    assert q4["q_p_value"] == pytest.approx(math.exp(-q4["q"] / 2))


def test_dersimonian_laird_collapses_without_heterogeneity_and_widens_with_it():
    fe = fixed_effect([0.02, 0.02, 0.02], [0.01, 0.01, 0.01])
    dl = dersimonian_laird([0.02, 0.02, 0.02], [0.01, 0.01, 0.01])
    assert dl["tau2"] == 0.0 and dl["se"] == pytest.approx(fe["se"])
    wide = dersimonian_laird([0.0, 0.02, 0.06], [0.01, 0.01, 0.01])
    assert wide["tau2"] > 0 and wide["se"] > fixed_effect([0.0, 0.02, 0.06], [0.01] * 3)["se"]
    hk = wide["hartung_knapp_descriptive"]
    assert hk["ci_high"] - hk["ci_low"] > wide["ci_high"] - wide["ci_low"]


def test_supported_requires_every_condition():
    ok = decide_combined([_row(0.03, 0.005)] * 3, NULL_CONTROLS)
    assert ok["decision"] == "supported"
    low = decide_combined([_row(0.012, 0.005)] * 3, NULL_CONTROLS)
    assert (
        low["decision"] == "inconclusive" and not low["conditions"]["fixed_effect_lower_above_sug"]
    )
    het = decide_combined([_row(0.03, 0.003), _row(0.03, 0.003), _row(0.08, 0.003)], NULL_CONTROLS)
    assert het["conditions"]["fixed_effect_lower_above_sug"]
    assert not het["conditions"]["i_squared_not_strong"] and het["decision"] == "inconclusive"
    blocked = {**NULL_CONTROLS, "random_features": [(0.002, 0.001, 0.003)] * 3}
    out = decide_combined([_row(0.03, 0.005)] * 3, blocked)
    assert out["decision"] == "inconclusive" and not out["conditions"]["pooled_controls_clear"]


def test_not_supported_wording_and_validity_failure():
    null = decide_combined([_row(0.0, 0.004)] * 3, NULL_CONTROLS)
    assert null["decision"] == "not_supported_or_inconclusive"
    below = decide_combined([_row(0.003, 0.001)] * 3, NULL_CONTROLS)  # upper bound under 0.01
    assert below["decision"] == "not_supported_or_inconclusive"
    invalid = decide_combined([_row(0.03, 0.005)] * 3, NULL_CONTROLS, study3_valid=False)
    assert invalid["decision"] == "inconclusive"
    with pytest.raises(CombineError):
        decide_combined([_row(0.03, 0.005)] * 2, NULL_CONTROLS)


def test_combine_from_files(tmp_path):
    def blk(e, lo, hi):
        return {"estimate": e, "ci_low": lo, "ci_high": hi}

    ctl = {n: blk(0.0, -0.001, 0.001) for n in NULL_CONTROLS}
    study = {"primary": blk(0.03, 0.02, 0.04), "controls": ctl}
    prior = {"smallest_useful_gain": 0.01, "i_squared_max_percent": 50.0, "studies": [study, study]}
    held = {
        "primary_contrast_output_minus_fused_brier": blk(0.03, 0.02, 0.04),
        "control_contrasts": ctl,
        "validity": {"failures": []},
        "decision": "supported",
    }
    (tmp_path / "p.json").write_text(json.dumps(prior), encoding="utf-8")
    (tmp_path / "h.json").write_text(json.dumps(held), encoding="utf-8")
    out = combine_from_files(tmp_path / "p.json", tmp_path / "h.json")
    assert (
        out["decision"] == "supported"
        and out["study3_decision_by_single_study_rule"] == "supported"
    )
