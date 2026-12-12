"""Report rebuild: pins are verified, tables are derived from stored numbers, nothing is overwritten.

Fixtures are synthetic stand-ins with the shape of the stored result files; they are not results.
"""

from __future__ import annotations

import json

import pytest

from biprism import report


def _ci(est, half):
    return {"estimate": est, "ci_low": est - half, "ci_high": est + half}


def _pred(model, dataset, label, est):
    unit = {
        "n_test": 100,
        "primary_contrast_output_minus_fused_brier": _ci(est, 0.01),
        "secondary_contrasts": {"output_plus_question_state_minus_fused": _ci(0.001, 0.01)},
        "validity": {"ambiguous_share": 0.02},
        "table": {"output": {"brier": 0.2, "auroc": 0.6, "ece": 0.02}},
    }
    return {
        "model": model,
        "dataset": dataset,
        "label": label,
        "primary_layer": 17,
        "decision": "supported",
        "decision_reason": "synthetic",
        "share_before_answer": {"share": 0.5},
        "units": {"17": unit},
    }


def _steer(est):
    d = {"estimate": est, "lo95": est - 0.01, "hi95": est + 0.01}
    return {
        "model": "G4",
        "claim": "M",
        "label": "j1",
        "verdict": "no effect larger than tau found",
        "targets": {"q17": {"label": "negative", "D": d, "validity_problems": []}},
    }


@pytest.fixture
def world(tmp_path):
    repo, lab = tmp_path / "repo", tmp_path / "lab"
    gen = lab / "experiments" / "Results" / "gen"
    gen.mkdir(parents=True)
    (gen / "pred-G4-nqopen-j1.json").write_text(json.dumps(_pred("G4", "nqopen", "j1", 0.03)))
    (gen / "steer-G4-M-j1.json").write_text(json.dumps(_steer(0.002)))
    (lab / "experiments" / "Runs" / "exp017-heldout-nqopen").mkdir(parents=True)
    heldout = {"primary_contrast_output_minus_fused_brier": _ci(0.03, 0.003)}
    (lab / "experiments/Runs/exp017-heldout-nqopen/heldout.json").write_text(json.dumps(heldout))
    (lab / "experiments/Runs/exp017-heldout-nqopen/combined.json").write_text("{}")
    (lab / "experiments/Runs/causal1-result.json").write_text(
        json.dumps({**_steer(0.001), "model": "G4", "claim": "x"})
    )
    (repo / "docs" / "validation").mkdir(parents=True)
    prior = {
        "studies": [
            {"id": "study-1", "primary": _ci(0.029, 0.02)},
            {"id": "study-2", "primary": _ci(0.021, 0.015)},
        ]
    }
    (repo / "docs/validation/prior-studies-h1.json").write_text(json.dumps(prior))
    return repo, lab


def test_pins_rebuild_and_outputs(world, tmp_path):
    repo, lab = world
    pins = report.make_pins(repo, lab)
    out = tmp_path / "out"
    summary = report.rebuild(repo, lab, pins, out)
    assert (out / "reliability_units.csv").read_text().count("\n") == 2
    pooling = (out / "h1_pooling.md").read_text()
    assert "without NQ-Open" in pooling and "0.0300" in pooling
    assert "<svg" in (out / "figure_causal.svg").read_text()
    assert set(summary["outputs"]) >= {"causal_targets.csv", "figure_reliability.svg"}
    with pytest.raises(FileExistsError):
        report.rebuild(repo, lab, pins, out)


def test_changed_or_missing_artifact_is_refused(world, tmp_path):
    repo, lab = world
    pins = report.make_pins(repo, lab)
    steer = lab / "experiments/Results/gen/steer-G4-M-j1.json"
    steer.write_text(json.dumps(_steer(0.5)))
    with pytest.raises(report.ReportError, match="changed: experiments/Results/gen/steer"):
        report.verify_pins(pins, repo, lab)
    steer.unlink()
    with pytest.raises(report.ReportError, match="missing"):
        report.verify_pins(pins, repo, lab)


def test_pool_without_nqopen_is_wider_than_pool_with_it(world):
    prior = json.loads((world[0] / "docs/validation/prior-studies-h1.json").read_text())
    rows = report.h1_pooling(prior, {"primary_contrast_output_minus_fused_brier": _ci(0.03, 0.003)})
    full, rest = rows[-2], rows[-1]
    assert rest["ci_high"] - rest["ci_low"] > full["ci_high"] - full["ci_low"]
    assert sum(r["weight_share"] for r in rows[:3]) == pytest.approx(1.0)


def test_cli_writes_pins_once(world, tmp_path):
    repo, lab = world
    target = tmp_path / "pins.json"
    args = ["--repo-root", str(repo), "--lab-root", str(lab), "--write-pins", str(target)]
    assert report.main(args) == 0
    with pytest.raises(SystemExit):
        report.main(args)
    out = tmp_path / "o"
    ok = [
        "--repo-root",
        str(repo),
        "--lab-root",
        str(lab),
        "--pins",
        str(target),
        "--out",
        str(out),
    ]
    assert report.main(ok) == 0
    with pytest.raises(SystemExit):
        report.main(ok)


def test_line2_table_is_built_when_a_result_is_pinned(world, tmp_path):
    repo, lab = world
    mis = lab / "experiments" / "Results" / "mis"
    mis.mkdir(parents=True)
    result = {
        "study": "PRE-MIS-002",
        "decision": {"status": "inconclusive", "reason": "synthetic"},
        "gates": {"manipulation": {"wrong_rate_a": 0.1, "wrong_rate_b": 0.9}},
        "population": {"eligible": 10},
        "unit": {
            "n_test": 5,
            "primary_contrast_output_minus_fused_brier": _ci(0.01, 0.005),
            "secondary_contrasts": {"output_plus_question_state_minus_fused": _ci(0.0, 0.01)},
        },
    }
    (mis / "mis2-result.json").write_text(json.dumps(result))
    out = tmp_path / "o"
    report.rebuild(repo, lab, report.make_pins(repo, lab), out)
    assert "PRE-MIS-002" in (out / "line2_results.md").read_text()
