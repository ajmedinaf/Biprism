"""The records added after the closure must agree with the files they summarise."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "docs" / "validation"


def test_human_audit_is_current() -> None:
    path = ROOT / "scripts" / "rag_human_audit.py"
    spec = importlib.util.spec_from_file_location("rag_human_audit", path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    stored = json.loads((VAL / "pre-rag-001-human-audit.json").read_text(encoding="utf-8"))
    assert audit.result() == stored
    small = audit.agreement([("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")])
    assert (small["agreement"], small["kappa"]) == (0.75, 0.5)


def test_descriptive_scores_reproduce_the_frozen_gains() -> None:
    scores = json.loads((VAL / "mis6-line1-scores.json").read_text(encoding="utf-8"))
    frozen = json.loads((VAL / "mis6-line1-analysis.json").read_text(encoding="utf-8"))
    assert scores["held_out_rows"] == frozen["held_out_rows"]
    for name in ("h1a", "h1b"):
        contrast = scores["contrasts"][name.upper()[:2] + name[2]]
        assert contrast["gain"] == pytest.approx(frozen[f"{name}_gain"], abs=1e-6)
        assert contrast["ci95"] == pytest.approx(frozen[f"{name}_ci95"], abs=1e-6)
    table = {k: v["brier"] for k, v in scores["scores"].items()}
    gain = scores["contrasts"]["readout_beyond_ptrue"]["gain"]
    assert table["M0+BB+P(True)"] - table["M1+BB+P(True)"] == pytest.approx(gain, abs=1e-9)
