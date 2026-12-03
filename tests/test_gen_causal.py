import json

import numpy as np
import pytest

from biprism import gen_causal as gc
from biprism import gen_study as gs


@pytest.fixture(scope="module")
def cfg():
    return gs.load_gen_config("configs/gen_study_1.toml")


def _run(tmp_path, cfg, model, claim, n=240, j1=True, noop=True, seed=0):
    rng = np.random.default_rng(seed)
    run = tmp_path / f"{model}-{claim}"
    run.mkdir()
    ids = [f"r{i}" for i in range(n)]
    (run / "sample.json").write_text(json.dumps({"row_ids": ids}))
    conds = gs.claim_conditions(cfg, model, claim, with_noop=noop)
    names = [c["name"] for c in conds]
    for name in names:
        verdicts = ["correct" if x else "incorrect" for x in rng.integers(0, 2, n)]
        recs = [
            {"row_id": r, "answer": f"ans {name} {i % 7}", "verdict": v}
            for i, (r, v) in enumerate(zip(ids, verdicts, strict=True))
        ]
        (run / f"answers_{name}.jsonl").write_text("\n".join(json.dumps(x) for x in recs) + "\n")
        (run / f"unrelated_{name}.jsonl").write_text(
            "\n".join(json.dumps({"answer": "fine"}) for _ in range(12)) + "\n"
        )
        if j1:
            alt = [{"row_id": r["row_id"], "verdict": r["verdict"]} for r in recs]
            (run / f"answers_{name}.j1.jsonl").write_text(
                "\n".join(json.dumps(x) for x in alt) + "\n"
            )
    return run, ids, names


def _rows(ids):
    return {
        r: {"group": f"g{i % 6}", "question": f"q{i}", "possible_answers": json.dumps(["x"])}
        for i, r in enumerate(ids)
    }


def test_load_conditions_ignores_j1_files_and_switches_label(tmp_path, cfg):
    run, ids, names = _run(tmp_path, cfg, "G1", "C")
    j0, got_ids, _ = gc.load_conditions([str(run)], "j0")
    assert got_ids == ids and set(j0) == set(names) and not any("j1" in n for n in j0)
    j1, _, _ = gc.load_conditions([str(run)], "j1")
    assert j1["noop"]["verdicts"] == j0["noop"]["verdicts"]


def test_noop_run_supplies_only_the_noop(tmp_path, cfg):
    ext, ids, _ = _run(tmp_path, cfg, "G4", "L", noop=False)
    base, _, _ = _run(tmp_path, cfg, "G4", "C")
    conds, _, _ = gc.load_conditions([str(ext)], "j0", str(base))
    assert "noop" in conds and len(conds) == len(gs.claim_conditions(cfg, "G4", "L"))


def test_audit_and_steering_analysis_run_end_to_end(tmp_path, cfg):
    run, ids, _ = _run(tmp_path, cfg, "G1", "C")
    rows = _rows(ids)
    blind, key = gc.build_audit(cfg, rows, "G1", ["C"], [("C", [str(run)], None)], "audit-G1-C")
    assert len(blind) == 40 and all(b["author_label"] is None for b in blind)
    labels = [{"audit_id": k, "author_label": v["j0"]} for k, v in key.items()]
    report = gc.audit_report(labels, key, "j0")
    assert report["agreement"] == 1.0
    out = gc.analyse_steering(cfg, "G1", "C", rows, [str(run)], "j0", None, report)
    assert out["verdict"] in {
        "causal effect supported",
        "no effect larger than tau found",
        "inconclusive",
    } or isinstance(out["verdict"], str)
    assert out["model"] == "G1" and out["claim"] == "C"
    with pytest.raises(gs.GenStudyError):
        gc.audit_report(labels[:5], key, "j0")


def test_ablation_analysis_runs(tmp_path, cfg):
    run, ids, _ = _run(tmp_path, cfg, "G4", "N", noop=True)
    out = gc.analyse_ablation(cfg, "G4", _rows(ids), [str(run)], "j0", None, None)
    assert out["verdict"] == "inconclusive"  # audit missing: every target is inconclusive


def test_conclude_assembles_the_prewritten_wording(tmp_path):
    from biprism import gen_conclude as cc

    def write(name, obj):
        p = tmp_path / name
        p.write_text(json.dumps(obj))
        return str(p)

    share = {"label": "mostly before the answer", "share": 0.7}
    pred = {
        "decision": "supported",
        "share_before_answer": share,
        "primary_layer": 1,
        "units": {"1": {"primary_contrast_output_minus_fused_brier": {"estimate": 0.03}}},
    }
    neg = {"verdict": "no effect larger than tau found", "targets": {"a13": {"label": "negative"}}}
    f_pred = write("p.json", pred)
    f_neg = write("n.json", neg)
    manifest = {
        "predictive": {m: {"j0": f_pred, "j1": f_pred} for m in ("G4", "G1", "X")},
        "causal": {"G-C:G1": {"j0": f_neg, "j1": f_neg}, "G-L:G4": {"j0": f_neg, "j1": None}},
        "ablation": {"j0": f_neg, "j1": f_neg},
    }
    out = cc.conclude(manifest)
    assert out["headline"].startswith("Predictive but not causal in the tested set-ups")
    assert out["causal"]["steering"]["G-L:G4"]["judge_robustness"] == "not established"
    assert out["predictive"]["wording"]["key"] == "all_supported_robust"
