"""PRE-REL-002 analysis on synthetic data."""

import json

import numpy as np
import pytest

from biprism import rel2_analysis as a
from biprism.core.metrics import brier


def _study(signal: float, monkeypatch, n: int = 1200, dim: int = 12):
    monkeypatch.setattr(a, "N_ITEMS", n)
    monkeypatch.setattr(a, "CLASS_MIN", 50)
    monkeypatch.setattr(a, "SHUFFLES", 3)
    rng = np.random.default_rng(1)
    hard, known = rng.normal(size=n), rng.normal(size=n)
    wrong = rng.random(n) < 1 / (1 + np.exp(-(1.5 * hard + 1.5 * known)))
    records = [
        {
            "row_id": f"q{i}",
            "group": f"g{i % 60}",
            "samples": ["x"] * 5,
            "features": {
                f: float(known[i] * (k == 1) + k * rng.normal()) for k, f in enumerate(a.FEATURES)
            },
            "ptrue_logit": float(-known[i] + rng.normal()),
            "self_consistency": float(rng.random()),
            "semantic_entropy": float(rng.random()),
            "question_tokens": 9,
            "question_type": "who" if i % 2 else "when",
            "n_gold": 1 + i % 3,
            "source": "xyz"[i % 3],
            "correct": not wrong[i],
            "truncated": False,
            "abstained": False,
            "empty": False,
        }
        for i in range(n)
    ]
    states = rng.normal(size=(n, 2, dim)).astype(np.float32)
    states[:, :, 0] += (signal * hard)[:, None]
    return records, states


def test_signal_is_supported_and_every_metric_is_saved(monkeypatch) -> None:
    records, states = _study(2.0, monkeypatch)
    result, rows = a.analyse(records, states, resamples=200)
    assert all(result["gates"].values()) and result["decision"] == "supported"
    assert a.missing_fields(result) == []
    json.dumps(result, allow_nan=False)
    test = [r for r in rows if r["part"] == "test"]
    y = np.array([r["incorrect"] for r in test], dtype=float)
    p = np.array([r["p_incorrect"]["B+S"] for r in test])
    assert brier(y, p) == pytest.approx(result["scores"]["B+S"]["brier"], abs=1e-4)
    del result["scores"]["B"]["ece"]
    assert a.missing_fields(result) == ["B: ece"]


def test_noise_is_not_supported(monkeypatch) -> None:
    result, _ = a.analyse(*_study(0.0, monkeypatch), resamples=200)
    assert result["decision"] in {"not supported", "inconclusive"}


def test_a_failed_gate_hides_the_gain(monkeypatch) -> None:
    records, states = _study(2.0, monkeypatch)
    for r in records[:200]:
        r["truncated"] = True
    result, rows = a.analyse(records, states)
    assert result["decision"] == "cannot be established"
    assert "contrasts" not in result and rows == []


def test_parts_never_share_a_group() -> None:
    groups = np.repeat([f"block-{i:03d}" for i in range(92)], 47)
    part = a.split_parts(groups)
    assert all(len(set(part[groups == g])) == 1 for g in set(groups))
    assert [round(float((part == k).mean()), 2) for k in ("dev", "cal", "test")] == [
        0.45,
        0.15,
        0.4,
    ]


@pytest.mark.parametrize(
    ("estimate", "ci", "control", "decision", "strict"),
    [
        (0.02, (0.012, 0.03), 0.0, "supported", True),
        (0.02, (0.004, 0.03), 0.0, "supported", False),
        (0.008, (0.004, 0.012), 0.0, "inconclusive", False),
        (0.002, (-0.004, 0.008), 0.0, "not supported", False),
        (0.02, (0.012, 0.03), 0.002, "cannot be established", False),
        (0.02, (0.012, 0.03), 0.0008, "supported", True),
    ],
)
def test_rule(estimate, ci, control, decision, strict) -> None:
    def gain(value, interval):
        return {"brier_gain": {"estimate": value, "ci95": list(interval)}}

    out = a.decide(
        {
            "primary": gain(estimate, ci),
            "control_shuffled": gain(control, (control / 2, control * 2)),
            "control_random": gain(0.0, (-0.001, 0.001)),
        }
    )
    assert (out["decision"], out["meets_line1_rule"]) == (decision, strict)
