"""Descriptive scores of PRE-MIS-006 on synthetic arrays."""

import numpy as np
import pytest

from biprism.mis6_analysis import analyse
from biprism.mis6_scores import check_frozen, predictor_scores, score_table


def _arrays(n: int = 700, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(float)
    return {
        "gate_ok": True,
        "ambiguous_share": 0.0,
        "m0": np.c_[y + rng.normal(size=n) * 2, rng.normal(size=n)],
        "bb": np.c_[y + rng.normal(size=n) * 2, rng.normal(size=n)],
        "readout": np.c_[y + rng.normal(size=n), rng.normal(size=(n, 4))],
        "y": y,
        "groups": np.array([f"g{i % 40}" for i in range(n)]),
    }


def test_table_reproduces_the_frozen_gains() -> None:
    arrays = _arrays()
    table = score_table(arrays, ptrue=arrays["bb"][:, 0])
    check_frozen(table, analyse(arrays))
    assert table["scores"]["M1"]["auroc"] > table["scores"]["M0"]["auroc"]
    assert "readout_beyond_ptrue" in table["contrasts"]
    with pytest.raises(SystemExit):
        check_frozen(table, {"h1a_gain": 0.5, "h1b_gain": 0.5})


def test_curve_ends_at_the_overall_error_rate() -> None:
    y = np.array([0.0] * 60 + [1.0] * 40)
    out = predictor_scores(y, y * 0.8 + 0.1 + np.linspace(0, 0.01, 100))
    assert out["auroc"] == 1.0
    assert out["risk_coverage"][-1] == {"coverage": 1.0, "risk": pytest.approx(0.4)}
    assert out["risk_coverage"][0]["risk"] == 0.0
    assert out["coverage_at_90"] == pytest.approx(0.66)
