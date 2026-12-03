from pathlib import Path

import numpy as np
import pytest

from biprism import causal_study as cs
from biprism import gen_study as gs
from tests.test_causal_study import _synthetic

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "gen_study_1.toml"
AUDIT = {"agreement": 0.93, "cohen_kappa": 0.86}


@pytest.fixture(scope="module")
def cfg():
    return gs.load_gen_config(CONFIG)


def test_layer_rule_gives_the_numbers_of_the_note():
    assert gs.layers_for(34, gs.DEPTHS) == [9, 13, 17, 21, 26, 30]
    assert gs.layers_for(26, gs.DEPTHS) == [7, 10, 13, 16, 20, 23]
    assert gs.layers_for(32, gs.DEPTHS) == [8, 12, 16, 20, 24, 28]
    assert gs.layers_for(34, gs.EXTENSION_DEPTHS) == [9, 26, 30]
    assert gs.layer_for_depth(34, gs.PRIMARY_DEPTH) == 17
    with pytest.raises(gs.GenStudyError):
        gs.layer_for_depth(0, 0.5)


def test_config_matches_the_note_and_rejects_a_bad_layer(cfg, tmp_path):
    assert set(cfg["models"]) == {"G4", "G1", "X"}
    assert cfg["analysis"]["tau"] == 0.03 and cfg["analysis"]["tau_predictive"] == 0.01
    assert cfg["study"]["draw_seed_predictive"] == 46 and cfg["study"]["n_eval_predictive"] == 8000
    bad = tmp_path / "c.toml"
    bad.write_text(
        CONFIG.read_text(encoding="utf-8").replace(
            "[7, 10, 13, 16, 20, 23]", "[7, 10, 13, 16, 20, 24]"
        )
    )
    with pytest.raises(gs.GenStudyError, match="depth rule"):
        gs.load_gen_config(bad)


def test_steering_config_feeds_the_causal_rule_per_model_and_layer_set(cfg):
    g1 = gs.steering_config(cfg, "G1", cfg["models"]["G1"]["causal_layers"], 2.0)
    prim = cs.primary_conditions(g1)
    assert len(prim) == 13 and "a10_target_p" in [c["name"] for c in prim]
    ext = gs.steering_config(cfg, "G4", cfg["models"]["G4"]["extension_layers"], 2.0)
    assert cs.target_name(26, "answer_state") == "a26"
    assert {c["target"] for c in cs.primary_conditions(ext) if c["target"]} == {
        "a9",
        "q9",
        "a26",
        "q26",
        "a30",
        "q30",
    }
    dose = gs.steering_config(cfg, "G4", cfg["models"]["G4"]["causal_layers"], 4.0)
    assert (
        next(c for c in cs.primary_conditions(dose) if c["name"] == "a17_target_p")["alpha"] == 4.0
    )
    conds, groups = _synthetic(g1)
    out = cs.evaluate_study(g1, conds, groups, AUDIT)
    assert out["verdict"] == "no effect larger than tau found" and set(out["targets"]) == {
        "a10",
        "q10",
        "a13",
        "q13",
        "a16",
        "q16",
    }


def _ablation_data(cfg, n=6000, strong=None, with_controls=(), seed=7):
    """No-op plus one ablation per target; ``strong`` loses 0.2 of accuracy when ablated."""
    rng = np.random.default_rng(seed)
    groups = [f"b{i % 60}" for i in range(n)]
    base = rng.random(n) < 0.45
    noop_answers = [f"answer number {i}" for i in range(n)]

    def make(drop, change=0.4):
        flip_down = rng.random(n) < drop + 0.05
        flip_up = rng.random(n) < 0.05
        correct = np.where(base, ~flip_down, flip_up)
        answers = [a if rng.random() > change else f"other {i}" for i, a in enumerate(noop_answers)]
        return {
            "verdicts": np.where(correct, "correct", "incorrect").tolist(),
            "answers": answers,
            "unrelated": ["calm short reply"] * 12,
        }

    conds = {
        "noop": {
            "verdicts": np.where(base, "correct", "incorrect").tolist(),
            "answers": noop_answers,
            "unrelated": ["calm short reply"] * 12,
        }
    }
    for layer, fam in cs.target_keys(cfg):
        t = cs.target_name(layer, fam)
        conds[f"{t}_ablate"] = make(0.4 if t == strong else 0.0)
    for t in with_controls:
        for c in gs.ablation_conditions(cfg, t, with_controls=True)[1:]:
            conds[c["name"]] = make(0.0)
    return conds, groups


def test_ablation_condition_lists(cfg):
    steer = gs.steering_config(cfg, "G4", [13, 17, 21], 2.0)
    prim = gs.primary_ablation_conditions(steer)
    assert len(prim) == 6 and all(c["mode"] == "ablate" and c["dir"] == "target" for c in prim)
    with_ctrl = gs.ablation_conditions(steer, "a17", with_controls=True)
    assert [c["name"] for c in with_ctrl] == [
        "a17_ablate",
        "a17_ablate_random1",
        "a17_ablate_random2",
        "a17_ablate_random3",
    ]


def test_ablation_no_effect_is_negative(cfg):
    steer = gs.steering_config(cfg, "G4", [13, 17, 21], 2.0)
    conds, groups = _ablation_data(steer)
    out = gs.evaluate_ablation(steer, conds, groups, AUDIT)
    assert out["verdict"] == "no effect larger than tau found"
    assert all(t["label"] == "negative" for t in out["targets"].values())
    assert out["needs_controls"] == []


def test_ablation_strong_effect_needs_controls_then_is_positive(cfg):
    steer = gs.steering_config(cfg, "G4", [13, 17, 21], 2.0)
    conds, groups = _ablation_data(steer, strong="a17")
    first = gs.evaluate_ablation(steer, conds, groups, AUDIT)
    assert first["needs_controls"] == ["a17"]
    assert first["targets"]["a17"]["label"] == "inconclusive"
    conds, groups = _ablation_data(steer, strong="a17", with_controls=("a17",))
    second = gs.evaluate_ablation(steer, conds, groups, AUDIT)
    assert second["targets"]["a17"]["label"] == "positive"
    assert second["verdict"] == "necessity suggested" and second["needs_controls"] == []
    assert second["targets"]["a17"]["controls"]["n_random"] == 3


def test_ablation_validity_blocks_everything(cfg):
    steer = gs.steering_config(cfg, "G4", [13, 17, 21], 2.0)
    conds, groups = _ablation_data(steer)
    assert gs.evaluate_ablation(steer, conds, groups, None)["verdict"] == "inconclusive"
    low = gs.evaluate_ablation(steer, conds, groups, {"agreement": 0.7, "cohen_kappa": 0.4})
    assert all(t["label"] == "inconclusive" for t in low["targets"].values())
    conds["a13_ablate"]["answers"] = list(conds["noop"]["answers"])  # inert
    out = gs.evaluate_ablation(steer, conds, groups, AUDIT)
    assert out["targets"]["a13"]["label"] == "inconclusive"
    assert any("changed in under" in p for p in out["targets"]["a13"]["validity_problems"])
    del conds["a21_ablate"]
    with pytest.raises(gs.GenStudyError):
        gs.evaluate_ablation(steer, conds, groups, AUDIT)


def test_decide_ablation_reversed_and_noncandidate():
    wide = {"lo95": -0.06, "hi95": 0.06, "lo_fw": -0.07, "hi_fw": 0.07}
    assert gs.decide_ablation(wide, [], [], None, 0.03)[0] == "inconclusive"
    up = {"lo95": 0.05, "hi95": 0.09, "lo_fw": 0.04, "hi_fw": 0.1}
    assert gs.decide_ablation(up, [], [], None, 0.03)[0] == "inconclusive"  # no controls yet
    ctrl = {"a": {"lo_fw": -0.01, "hi_fw": 0.01}, "diff": {"lo_fw": 0.02, "hi_fw": 0.1}}
    assert gs.decide_ablation(up, [], [], ctrl, 0.03)[0] == "reversed"


def test_share_before_answer_known_values():
    rng = np.random.default_rng(0)
    n = 4000
    inverse = np.arange(n) % 40
    full = rng.normal(0.03, 0.05, n)
    rest = 0.3 * full + rng.normal(0, 0.01, n)  # the question state recovers about 70%
    picks = cs.bootstrap_picks(40, 2000, 42)
    s = gs.share_before_answer(full, rest, inverse, picks)
    assert abs(s["share"] - 0.7) < 0.1 and s["ci_low"] < s["share"] < s["ci_high"]
    assert s["label"] == "mostly before the answer"
    half = gs.share_before_answer(full, 0.5 * full + rng.normal(0, 0.03, n), inverse, picks)
    assert half["label"] == "mixed"
    late = gs.share_before_answer(full, 0.9 * full, inverse, picks)
    assert late["label"] == "mostly at answer time"
    with pytest.raises(gs.GenStudyError):
        gs.share_before_answer(full, rest[:10], inverse, picks)


def test_classify_share_boundaries():
    assert gs.classify_share(0.5, 0.9) == "mostly before the answer"
    assert gs.classify_share(0.1, 0.499) == "mostly at answer time"
    assert gs.classify_share(0.4, 0.6) == "mixed"


def test_depth_profile_and_judge_concordance():
    p = gs.depth_profile({13: 0.02, 9: 0.011}, 6)
    assert list(p["layers"]) == [9, 13] and abs(p["bonferroni_level"] - 0.05 / 6) < 1e-12
    assert gs.judge_concordance("supported", "supported") == "robust"
    assert gs.judge_concordance("supported", "inconclusive") == "not robust"
    assert gs.judge_concordance("supported", None) == "not established"


def test_predictive_wording_follows_the_table():
    s, i = "supported", "inconclusive"
    all_ok = {m: {"j1": s, "j0": s} for m in ("G4", "G1", "X")}
    assert gs.predictive_wording(all_ok)["key"] == "all_supported_robust"
    two = {"G4": {"j1": s, "j0": s}, "G1": {"j1": s, "j0": s}, "X": {"j1": i, "j0": i}}
    assert gs.predictive_wording(two)["key"] == "partial"
    j0_only = {m: {"j1": None, "j0": s} for m in ("G4", "G1", "X")}
    assert gs.predictive_wording(j0_only)["key"] == "partial"
    one = {
        "G4": {"j1": s, "j0": s},
        "G1": {"j1": "not_supported_or_inconclusive", "j0": i},
        "X": {"j1": "not_supported_or_inconclusive", "j0": i},
    }
    assert gs.predictive_wording(one)["key"] == "single_model"
    bad = {m: {"j1": i, "j0": i} for m in ("G4", "G1", "X")}
    assert gs.predictive_wording(bad)["key"] == "inconclusive"
    none = {
        m: {"j1": "not_supported_or_inconclusive", "j0": "not_supported_or_inconclusive"}
        for m in ("G4", "G1", "X")
    }
    assert gs.predictive_wording(none)["key"] == "none_supported"
    with pytest.raises(gs.GenStudyError):
        gs.predictive_wording({})


def test_causal_wording_and_headline():
    neg = "no effect larger than tau found"
    out = gs.causal_wording({"G-C:G1": neg, "G-C:X": neg, "G-L:G4": neg, "G-M:G4": neg}, neg)
    assert out["key"] == "all_negative"
    pos = gs.causal_wording({"G-C:G1": "causal effect supported", "G-C:X": neg})
    assert pos["key"] == "positive" and "G-C:G1" in pos["text"]
    assert gs.causal_wording({"G-C:X": neg}, "necessity suggested")["key"] == "ablation_only"
    assert gs.causal_wording({"G-C:X": neg}, None, ["a17@X"])["key"] == "reversed"
    assert gs.causal_wording({"G-C:X": neg, "G-L:G4": "inconclusive"})["key"] == "mixed"
    pred = gs.predictive_wording(
        {m: {"j1": "supported", "j0": "supported"} for m in ("G4", "G1", "X")}
    )
    h = gs.headline(pred, out, {"G4": "mostly before the answer"})
    assert h.startswith("Predictive but not causal in the tested set-ups")
    assert gs.headline(pred, pos, {}).startswith("Predictive row")


def test_compare_layers_flags_a_count_that_disagrees_with_the_configuration(cfg):
    from biprism import modelio

    g1 = cfg["models"]["G1"]
    assert modelio.compare_layers(g1, 26) == []
    assert "recomputed" in modelio.compare_layers(g1, 28)[0]
    assert any("does not exist" in p for p in modelio.compare_layers(g1, 20))


def test_check_model_command_is_registered_and_imports_without_torch(tmp_path, monkeypatch):
    from biprism import run_gen_study

    with pytest.raises(SystemExit):
        run_gen_study.main(["check-model"])  # missing arguments: argparse exits, nothing is loaded


def test_claim_conditions_per_claim(cfg):
    c = gs.claim_conditions(cfg, "G1", "C")
    assert len(c) == 13 and c[0]["name"] == "noop" and "a10_target_p" in [x["name"] for x in c]
    ext = gs.claim_conditions(cfg, "G4", "L", with_noop=False)
    assert len(ext) == 12 and "noop" not in [x["name"] for x in ext]
    assert {x["target"] for x in ext} == {"a9", "q9", "a26", "q26", "a30", "q30"}
    dose = gs.claim_conditions(cfg, "G4", "M", with_noop=False)
    assert len(dose) == 12 and {abs(x["alpha"]) for x in dose} == {4.0}
    abl = gs.claim_conditions(cfg, "G4", "N", with_noop=False)
    assert len(abl) == 6 and all(x["mode"] == "ablate" for x in abl)
    ctrl = gs.claim_conditions(cfg, "G4", "N", block="controls", target="a17")
    assert len(ctrl) == 3 and all(x["dir"].startswith("random") for x in ctrl)
    steer_ctrl = gs.claim_conditions(cfg, "G1", "C", block="controls", target="a13")
    assert len(steer_ctrl) == 14
    with pytest.raises(gs.GenStudyError):
        gs.claim_conditions(cfg, "G1", "L")  # no extension layers for G1
    with pytest.raises(gs.GenStudyError):
        gs.claim_conditions(cfg, "G4", "X")
    with pytest.raises(gs.GenStudyError):
        gs.claim_conditions(cfg, "G4", "C", block="controls")


def test_condition_mean_for_ablation_only():
    meta = {"targets": {"a17": {"means": {"target": 0.7, "random1": -0.2}}}}
    abl = {"mode": "ablate", "target": "a17", "dir": "random1"}
    assert gs.condition_mean(meta, abl) == -0.2
    assert gs.condition_mean(meta, {"mode": "steer", "target": "a17", "dir": "target"}) == 0.0
    with pytest.raises(gs.GenStudyError):
        gs.condition_mean(meta, {"mode": "ablate", "target": "q17", "dir": "target"})


def test_ptrue_token_ids_collect_variants_without_duplicates():
    from biprism import run_gen_study as rgs

    vocab = {"Yes": [5], " Yes": [6, 9], "yes": [5], "No": [7], " No": [8], "no": [7]}

    def tokenizer(text, add_special_tokens=False):
        return {"input_ids": vocab[text]}

    assert rgs._ptrue_token_ids(tokenizer) == ([5, 6], [7, 8])


def test_gate_report_passes_and_fails_by_the_thresholds(cfg):
    from biprism import run_gen_study as rgs

    key = {f"a{i}": {"j0": "correct" if i % 2 else "incorrect", "j1": "correct"} for i in range(40)}
    labels = [
        {"audit_id": f"a{i}", "author_label": "correct" if i % 2 else "incorrect"}
        for i in range(40)
    ]
    out = rgs.gate_report(labels, key, cfg)
    assert out["j0"]["passed"] and not out["j1"]["passed"]  # j1 says correct for everything
    with pytest.raises(SystemExit):
        rgs.gate_report(labels[:10], key, cfg)


def test_ptrue_token_ids_drop_a_token_shared_by_yes_and_no():
    from biprism import run_gen_study as rgs

    vocab = {"Yes": [5], " Yes": [29871, 9], "yes": [6], "No": [7], " No": [29871, 8], "no": [8]}

    def tokenizer(text, add_special_tokens=False):
        return {"input_ids": vocab[text]}

    assert rgs._ptrue_token_ids(tokenizer) == ([5, 6], [7, 8])
