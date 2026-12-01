from pathlib import Path

import numpy as np
import pytest

from biprism import intervene as iv

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "causal_pilot_1.toml"
RULE = {
    "negative_half_width": 0.05,
    "max_empty_increase": 0.02,
    "length_ratio_min": 0.8,
    "length_ratio_max": 1.25,
}


def test_config_loads_and_is_valid():
    cfg = iv.load_causal_config(CONFIG)
    assert cfg["pilot"]["layer"] == 17 and cfg["intervention"]["noop_alpha"] == 0.0
    assert len(cfg["pilot"]["random_seeds"]) >= 5


def test_config_rejects_bad_alphas(tmp_path):
    bad = tmp_path / "c.toml"
    text = CONFIG.read_text(encoding="utf-8").replace("[-2.0, 2.0]", "[2.0, 2.0]")
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(iv.InterveneError):
        iv.load_causal_config(bad)


def test_readout_direction_is_unit_and_points_at_the_signal():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300).astype(float)
    X = rng.normal(size=(300, 30))
    X[:, 3] += 2.0 * (2 * y - 1)
    d = iv.readout_direction(X, y, 10.0)
    assert abs(np.linalg.norm(d) - 1) < 1e-12
    assert int(np.argmax(np.abs(d))) == 3 and d[3] > 0


def test_random_and_orthogonal_directions():
    base = iv.random_direction(50, 1)
    assert abs(np.linalg.norm(base) - 1) < 1e-12
    assert np.allclose(iv.random_direction(50, 1), base)
    orth = iv.orthogonal_direction(base, 2)
    assert abs(float(orth @ base)) < 1e-12 and abs(np.linalg.norm(orth) - 1) < 1e-12


def test_steer_and_ablate_on_numpy():
    d = iv.random_direction(8, 3)
    x = np.random.default_rng(4).normal(size=(5, 8))
    assert np.allclose(iv.steer(x, d, 0.0), x)
    assert np.allclose((iv.steer(x, d, 2.0) - x) @ d, 2.0)
    mu = 0.7
    assert np.allclose(iv.ablate(x, d, mu) @ d, mu)
    perp = x - np.outer(x @ d, d)
    assert np.allclose(iv.ablate(x, d, mu) - np.outer(iv.ablate(x, d, mu) @ d, d), perp)


def test_grouped_rate_change_detects_and_ignores():
    groups = np.repeat(np.arange(20), 10)
    base = np.zeros(200)
    up = base.copy()
    up[::2] = 1.0
    res = iv.grouped_rate_change(up, base, groups, 500, 42)
    assert res["estimate"] == pytest.approx(0.5) and res["ci_low"] > 0.3
    null = iv.grouped_rate_change(base, base, groups, 500, 42)
    assert null["estimate"] == 0 and null["ci_low"] == 0 == null["ci_high"]


def _rc(est, lo, hi):
    return {"estimate": est, "ci_low": lo, "ci_high": hi}


OK = (True, [])


def test_rule_positive():
    target = {"plus": _rc(0.10, 0.04, 0.16), "minus": _rc(-0.09, -0.15, -0.03)}
    controls = {"rand1": {"plus": _rc(0.01, -0.03, 0.05), "minus": _rc(-0.02, -0.06, 0.02)}}
    label, _ = iv.decide_causal(target, controls, {"plus": OK, "minus": OK}, RULE)
    assert label == "positive"


def test_rule_negative_needs_narrow_null_intervals():
    target = {"plus": _rc(0.0, -0.03, 0.03), "minus": _rc(0.01, -0.02, 0.04)}
    label, _ = iv.decide_causal(target, {}, {"plus": OK, "minus": OK}, RULE)
    assert label == "negative"
    wide = {"plus": _rc(0.0, -0.12, 0.12), "minus": _rc(0.01, -0.1, 0.1)}
    label, reason = iv.decide_causal(wide, {}, {"plus": OK, "minus": OK}, RULE)
    assert label == "inconclusive" and "wider" in reason


def test_rule_inconclusive_when_a_control_matches_or_side_effects_fail():
    target = {"plus": _rc(0.10, 0.04, 0.16), "minus": _rc(-0.09, -0.15, -0.03)}
    controls = {"rand1": {"plus": _rc(0.12, 0.05, 0.19), "minus": _rc(-0.01, -0.05, 0.03)}}
    label, reason = iv.decide_causal(target, controls, {"plus": OK, "minus": OK}, RULE)
    assert label == "inconclusive" and "control" in reason
    bad = (False, ["empty answers on rows rose by more than 0.02"])
    label, reason = iv.decide_causal(target, {}, {"plus": OK, "minus": bad}, RULE)
    assert label == "inconclusive" and "side-effect" in reason


def test_side_effects_limits():
    base = {
        "rows": {"empty_rate": 0.0, "mean_words": 10.0},
        "unrelated": {"empty_rate": 0.0, "mean_words": 12.0},
    }
    same = {
        "rows": {"empty_rate": 0.01, "mean_words": 11.0},
        "unrelated": {"empty_rate": 0.0, "mean_words": 12.0},
    }
    assert iv.side_effects_ok(same, base, RULE)[0]
    longer = {
        "rows": {"empty_rate": 0.0, "mean_words": 14.0},
        "unrelated": {"empty_rate": 0.0, "mean_words": 12.0},
    }
    ok, problems = iv.side_effects_ok(longer, base, RULE)
    assert not ok and "length" in problems[0]
    empty = {
        "rows": {"empty_rate": 0.1, "mean_words": 10.0},
        "unrelated": {"empty_rate": 0.0, "mean_words": 12.0},
    }
    assert not iv.side_effects_ok(empty, base, RULE)[0]


def test_torch_hook_noop_is_identity_and_modes_work():
    torch = pytest.importorskip("torch")
    d = iv.random_direction(6, 5)
    x = torch.randn(1, 4, 6).to(torch.bfloat16)
    noop = iv.make_hook("noop", None, 0.0, 0.0)
    assert noop(None, None, x) is x
    steer = iv.make_hook("steer", d, 3.0, 0.0)
    out = steer(None, None, (x, "kv"))
    assert out[1] == "kv" and out[0].dtype == x.dtype
    delta = (out[0].float() - x.float()) @ torch.as_tensor(d, dtype=torch.float32)
    assert torch.allclose(delta, torch.full_like(delta, 3.0), atol=0.1)
    zero = iv.make_hook("steer", d, 0.0, 0.0)(None, None, x)
    assert torch.equal(zero, x)
    ab = iv.make_hook("ablate", d, 0.5, 0.5)(None, None, x)
    proj = ab.float() @ torch.as_tensor(d, dtype=torch.float32)
    assert torch.allclose(proj, torch.full_like(proj, 0.5), atol=0.1)


def test_families_and_directions_for_the_runner():
    from biprism.run_causal import FAMILIES, build_directions, conditions_for

    cfg = iv.load_causal_config(CONFIG)
    sizes = {f: len(conditions_for(f, cfg)) for f in FAMILIES}
    assert sizes == {
        "noop": 1,
        "steer-readout": 2,
        "ablate-readout": 1,
        "steer-random": 10,
        "ablate-random": 5,
        "steer-shuffled": 2,
        "steer-orthogonal": 2,
    }
    assert conditions_for("noop", cfg)[0]["alpha"] == 0.0
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 120).astype(float)
    X = rng.normal(size=(120, 16))
    X[:, 0] += 1.5 * (2 * y - 1)
    built = build_directions(X, y, cfg)
    dirs = built["dirs"]
    assert {"readout", "shuffled", "orthogonal", "random1", "random5"} <= set(dirs)
    assert all(abs(np.linalg.norm(d) - 1) < 1e-9 for d in dirs.values())
    assert abs(float(dirs["orthogonal"] @ dirs["readout"])) < 1e-9
    assert built["sigma"] > 0
    assert abs(float(dirs["shuffled"] @ dirs["readout"])) < 0.9
