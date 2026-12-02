from pathlib import Path

import numpy as np
import pytest

from biprism import causal_study as cs

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "causal_study_1.toml"


@pytest.fixture(scope="module")
def cfg():
    return cs.load_study_config(CONFIG)


def test_config_matches_the_note(cfg):
    assert cfg["study"]["layers"] == [13, 17, 21]
    assert cfg["study"]["n_study"] == 3500 and cfg["analysis"]["tau"] == 0.03
    assert cfg["analysis"]["n_targets"] == 6 and len(cfg["directions"]["random_base_seeds"]) == 5


def test_config_rejects_wrong_target_count(cfg, tmp_path):
    bad = tmp_path / "c.toml"
    bad.write_text(CONFIG.read_text(encoding="utf-8").replace("n_targets = 6", "n_targets = 5"))
    with pytest.raises(cs.CausalStudyError):
        cs.load_study_config(bad)


def test_conditions_count(cfg):
    primary = cs.primary_conditions(cfg)
    assert len(primary) == 13 and primary[0]["name"] == "noop"
    names = [c["name"] for c in primary]
    assert len(set(names)) == 13 and "q17_target_p" in names and "a13_target_m" in names
    plus = next(c for c in primary if c["name"] == "a21_target_p")
    assert plus["alpha"] == 2.0
    controls = cs.control_conditions(cfg, "a17")
    assert len(controls) == 14 and {c["target"] for c in controls} == {"a17"}


def test_build_target_directions_and_reproducibility(cfg):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400).astype(float)
    X = rng.normal(size=(400, 40))
    X[:, 5] += 1.5 * (2 * y - 1)
    groups = np.array([f"g{i % 10}" for i in range(400)])
    t = cs.build_target(X, y, groups, 17, "answer_state", cfg)
    again = cs.build_target(X, y, groups, 17, "answer_state", cfg)
    other_layer = cs.build_target(X, y, groups, 13, "answer_state", cfg)
    other_family = cs.build_target(X, y, groups, 17, "question_state", cfg)
    assert t["name"] == "a17" and t["sigma"] > 0 and t["dev_oof_auroc"] > 0.7
    for name, d in t["dirs"].items():
        assert abs(np.linalg.norm(d) - 1) < 1e-9, name
        assert np.array_equal(d, again["dirs"][name])
    assert t["dirs"]["target"][5] > 0 and int(np.argmax(np.abs(t["dirs"]["target"]))) == 5
    assert abs(float(t["dirs"]["orthogonal"] @ t["dirs"]["target"])) < 1e-9
    assert len([k for k in t["dirs"] if k.startswith("random")]) == 5
    assert not np.allclose(t["dirs"]["random1"], t["dirs"]["random2"])
    assert not np.allclose(t["dirs"]["random1"], other_layer["dirs"]["random1"])
    assert not np.allclose(t["dirs"]["random1"], other_family["dirs"]["random1"])


def test_accuracy_array_and_sensitivity():
    v = ["correct", "incorrect", "ambiguous"]
    a = cs.accuracy_array(v)
    assert a[0] == 1 and a[1] == 0 and np.isnan(a[2])
    assert cs.accuracy_array(v, ambiguous_as_incorrect=True)[2] == 0


def _data(n=1200, effect=0.0, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.array([f"b{i % 40}" for i in range(n)])
    labels, inverse = np.unique(groups, return_inverse=True)
    base = (rng.random(n) < 0.45).astype(float)
    flip_p = rng.random(n) < 0.1
    plus = np.where(flip_p, 1 - base, base)
    minus = np.where(rng.random(n) < 0.1, 1 - base, base)
    if effect:
        up = rng.random(n) < effect
        plus = np.where(up, 1.0, plus)
    return inverse, len(labels), plus, minus


def test_summarize_covers_a_known_mean(cfg):
    inverse, nb, plus, minus = _data()
    picks = cs.bootstrap_picks(nb, 2000, 42)
    s = cs.summarize(plus - minus, inverse, picks, cfg)
    assert s["lo95"] <= s["estimate"] <= s["hi95"]
    assert s["lo_fw"] <= s["lo95"] and s["hi_fw"] >= s["hi95"]  # family-wise interval is wider
    assert s["n_blocks"] == 40 and s["n_rows"] == 1200
    again = cs.summarize(plus - minus, inverse, cs.bootstrap_picks(nb, 2000, 42), cfg)
    assert again == s


def test_summarize_drops_nan_rows(cfg):
    inverse, nb, plus, minus = _data()
    v = plus - minus
    v[:100] = np.nan
    s = cs.summarize(v, inverse, cs.bootstrap_picks(nb, 500, 1), cfg)
    assert s["n_rows"] == 1100


def test_summarize_no_effect_is_negative_with_enough_rows(cfg):
    inverse, nb, plus, minus = _data(n=6000, seed=3)
    s = cs.summarize(plus - minus, inverse, cs.bootstrap_picks(nb, 2000, 42), cfg)
    assert cs.primary_class(s, 0.03) == "negative"


def test_row_d_and_controls():
    acc = {
        "a17_target_p": np.array([1.0, 1, 0]),
        "a17_target_m": np.array([0.0, 1, 0]),
        "a17_shuffled_p": np.array([1.0, 0, 0]),
        "a17_shuffled_m": np.array([1.0, 0, 0]),
        "a17_random1_p": np.array([1.0, 1, 1]),
        "a17_random1_m": np.array([0.0, 1, 1]),
        "a17_random2_p": np.array([0.0, 1, 1]),
        "a17_random2_m": np.array([0.0, 1, 1]),
    }
    assert list(cs.row_d(acc, "a17", "target")) == [1, 0, 0]
    assert list(cs.control_rows(acc, "a17", "shuffled")) == [0, 0, 0]
    assert list(cs.control_rows(acc, "a17", "random")) == [0.5, 0, 0]
    assert cs.control_rows(acc, "a17", "orthogonal") is None
    assert cs.control_rows(acc, "q17", "random") is None


def test_v1_v3_v4(cfg):
    assert cs.v1_condition({"correct": 500, "incorrect": 600, "ambiguous": 10}, cfg) == []
    assert cs.v1_condition({"correct": 50, "incorrect": 600, "ambiguous": 10}, cfg)
    assert cs.v1_condition({"correct": 500, "incorrect": 500, "ambiguous": 100}, cfg)
    assert cs.text_change_rate(["a", "b", "c", "d"], ["a", "x", "y", "d"]) == 0.5
    assert cs.v3_not_inert(0.5, 0.3, cfg) == []
    assert cs.v3_not_inert(0.5, 0.1, cfg)
    assert cs.audit_validity({"agreement": 0.9, "cohen_kappa": 0.8}, cfg) == []
    assert len(cs.audit_validity({"agreement": 0.7, "cohen_kappa": 0.5}, cfg)) == 2
    assert cs.audit_validity({"agreement": None, "cohen_kappa": None}, cfg)


def test_select_audit_is_deterministic_and_sorted():
    pairs = [(f"r{i}", f"c{j}") for i in range(30) for j in range(4)]
    a = cs.select_audit(pairs, 40, 47)
    assert a == cs.select_audit(pairs, 40, 47) and a == sorted(a) and len(set(a)) == 40
    with pytest.raises(cs.CausalStudyError):
        cs.select_audit(pairs[:10], 40, 47)


def test_mean_kl():
    ref = np.log(np.array([[0.5, 0.5], [0.9, 0.1]]))
    assert cs.mean_kl(ref, ref) == pytest.approx(0.0)
    new = np.log(np.array([[0.25, 0.75], [0.9, 0.1]]))
    expected = (0.5 * np.log(0.5 / 0.25) + 0.5 * np.log(0.5 / 0.75)) / 2
    assert cs.mean_kl(ref, new) == pytest.approx(expected)


def iv_(lo95, hi95, lo_fw, hi_fw, est=0.0):
    return {"estimate": est, "lo95": lo95, "hi95": hi95, "lo_fw": lo_fw, "hi_fw": hi_fw}


CLEAN = {
    "shuffled": {"d": iv_(-0.02, 0.02, -0.03, 0.03), "diff": iv_(0, 0, 0.01, 0.09)},
    "orthogonal": {"d": iv_(-0.02, 0.02, -0.03, 0.03), "diff": iv_(0, 0, 0.012, 0.09)},
    "random": {"d": iv_(-0.01, 0.01, -0.015, 0.015), "diff": iv_(0, 0, 0.02, 0.09)},
}


def test_primary_class():
    assert cs.primary_class(iv_(-0.02, 0.02, -0.03, 0.03), 0.03) == "negative"
    assert cs.primary_class(iv_(0.04, 0.09, 0.031, 0.1), 0.03) == "candidate_positive"
    assert cs.primary_class(iv_(-0.09, -0.04, -0.1, -0.031), 0.03) == "candidate_reversed"
    assert cs.primary_class(iv_(0.0, 0.06, -0.01, 0.07), 0.03) == "inconclusive"
    # lower bound exactly at tau does not clear it
    assert cs.primary_class(iv_(0.03, 0.09, 0.03, 0.1), 0.03) == "inconclusive"


def test_decide_target_positive_needs_everything():
    d = iv_(0.04, 0.09, 0.031, 0.1, 0.065)
    assert cs.decide_target(d, [], [], CLEAN, 0.03)[0] == "positive"
    assert cs.decide_target(d, ["judge"], [], CLEAN, 0.03)[0] == "inconclusive"
    assert cs.decide_target(d, [], ["S2"], CLEAN, 0.03)[0] == "inconclusive"
    assert cs.decide_target(d, [], [], None, 0.03) == (
        "inconclusive",
        "candidate for positive; control block not run",
    )
    weak = {**CLEAN, "random": {"d": CLEAN["random"]["d"], "diff": iv_(0, 0, -0.01, 0.05)}}
    assert "random" in cs.decide_target(d, [], [], weak, 0.03)[1]
    dirty = {
        **CLEAN,
        "shuffled": {"d": iv_(0.01, 0.05, 0.005, 0.06), "diff": CLEAN["shuffled"]["diff"]},
    }
    label, reason = cs.decide_target(d, [], [], dirty, 0.03)
    assert label == "inconclusive" and "control itself" in reason
    partial = {k: v for k, v in CLEAN.items() if k != "orthogonal"}
    assert "missing" in cs.decide_target(d, [], [], partial, 0.03)[1]


def test_decide_target_negative_and_reversed():
    neg = iv_(-0.02, 0.02, -0.03, 0.03)
    assert cs.decide_target(neg, [], [], None, 0.03)[0] == "negative"
    assert cs.decide_target(neg, ["inert"], [], None, 0.03)[0] == "inconclusive"
    rev = iv_(-0.09, -0.04, -0.1, -0.031)
    mirrored = {
        k: {"d": iv_(-0.02, 0.02, -0.03, 0.03), "diff": iv_(0, 0, -0.09, -0.01)}
        for k in ("shuffled", "orthogonal", "random")
    }
    assert cs.decide_target(rev, [], [], mirrored, 0.03)[0] == "reversed"


def test_decide_study():
    assert cs.decide_study({"a17": "positive", "q17": "negative"})[0] == "causal effect supported"
    assert (
        cs.decide_study({"a17": "negative", "q17": "negative"})[0]
        == "no effect larger than tau found"
    )
    assert cs.decide_study({"a17": "negative", "q17": "inconclusive"})[0] == "inconclusive"
    assert cs.decide_study({"a17": "reversed", "q17": "negative"})[0] == "inconclusive"


def _synthetic(cfg, n=6000, strong=None, with_controls=(), seed=5):
    """Conditions with known truth: ``strong`` is a target whose +/- sides differ by 0.2."""
    rng = np.random.default_rng(seed)
    groups = [f"b{i % 60}" for i in range(n)]
    base_correct = rng.random(n) < 0.45
    noop_answers = [f"answer number {i}" for i in range(n)]

    def make(p_correct, change=0.5):
        # like the pilot: most verdicts stay as in the no-op, a few flip (SD of D about 0.4)
        flip_up = rng.random(n) < max(p_correct - 0.45, 0.0) + 0.05
        flip_down = rng.random(n) < max(0.45 - p_correct, 0.0) + 0.05
        correct = np.where(base_correct, ~flip_down, flip_up)
        verdicts = np.where(correct, "correct", "incorrect").tolist()
        answers = [
            a if rng.random() > change else f"other reply {i}" for i, a in enumerate(noop_answers)
        ]
        return {"verdicts": verdicts, "answers": answers, "unrelated": ["calm short reply"] * 12}

    conds = {
        "noop": {
            "verdicts": np.where(base_correct, "correct", "incorrect").tolist(),
            "answers": noop_answers,
            "unrelated": ["calm short reply"] * 12,
        }
    }
    for c in cs.primary_conditions(cfg)[1:]:
        t = c["target"]
        sign = 1 if c["name"].endswith("_p") else -1
        p = 0.45 + (0.1 * sign if t == strong else 0.0)
        conds[c["name"]] = make(p)
    for t in with_controls:
        for c in cs.control_conditions(cfg, t):
            conds[c["name"]] = make(0.45)
    return conds, groups


def test_evaluate_study_no_effect_is_negative_everywhere(cfg):
    conds, groups = _synthetic(cfg)
    out = cs.evaluate_study(cfg, conds, groups, {"agreement": 0.93, "cohen_kappa": 0.86})
    assert out["verdict"] == "no effect larger than tau found"
    assert all(t["label"] == "negative" for t in out["targets"].values())
    assert out["needs_controls"] == [] and out["n_rows"] == 6000


def test_evaluate_study_strong_effect_needs_controls_then_is_positive(cfg):
    conds, groups = _synthetic(cfg, strong="a17")
    audit = {"agreement": 0.93, "cohen_kappa": 0.86}
    first = cs.evaluate_study(cfg, conds, groups, audit)
    assert first["needs_controls"] == ["a17"]
    assert first["targets"]["a17"]["label"] == "inconclusive"
    assert first["verdict"] == "inconclusive"
    conds, groups = _synthetic(cfg, strong="a17", with_controls=("a17",))
    second = cs.evaluate_study(cfg, conds, groups, audit)
    assert second["targets"]["a17"]["label"] == "positive"
    assert second["verdict"] == "causal effect supported"
    assert second["needs_controls"] == []


def test_evaluate_study_audit_failure_caps_everything(cfg):
    conds, groups = _synthetic(cfg, strong="a17", with_controls=("a17",))
    low = cs.evaluate_study(cfg, conds, groups, {"agreement": 0.7, "cohen_kappa": 0.4})
    assert low["verdict"] == "inconclusive"
    assert all(t["label"] == "inconclusive" for t in low["targets"].values())
    none = cs.evaluate_study(cfg, conds, groups, None)
    assert "missing" in none["targets"]["a13"]["validity_problems"][0]


def test_evaluate_study_inert_intervention_is_never_negative(cfg):
    conds, groups = _synthetic(cfg)
    for name in ("a13_target_p", "a13_target_m"):
        conds[name]["answers"] = list(conds["noop"]["answers"])
    out = cs.evaluate_study(cfg, conds, groups, {"agreement": 0.93, "cohen_kappa": 0.86})
    assert out["targets"]["a13"]["label"] == "inconclusive"
    assert any("changed in under" in p for p in out["targets"]["a13"]["validity_problems"])


def test_evaluate_study_side_effect_blocks_positive(cfg):
    conds, groups = _synthetic(cfg, strong="q21", with_controls=("q21",))
    conds["q21_target_p"]["answers"] = [
        a + " extra extra extra extra" for a in conds["q21_target_p"]["answers"]
    ]
    out = cs.evaluate_study(cfg, conds, groups, {"agreement": 0.93, "cohen_kappa": 0.86})
    assert out["targets"]["q21"]["label"] == "inconclusive"
    assert out["targets"]["q21"]["side_effect_problems"]
    assert out["verdict"] == "inconclusive"
