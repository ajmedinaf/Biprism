import json
from argparse import Namespace

import numpy as np
import pytest

from biprism import causal_study as cs
from biprism import run_causal_study as rcs
from tests.test_causal_study import CONFIG, _synthetic

N_DEV = 300


def _table(path, n=N_DEV):
    lines = ["question\tgroup\tpossible_answers\tsource\tsource_index"]
    for i in range(n):
        lines.append(f"question {i}\tblock-{i % 12:03d}\t{json.dumps([f'gold {i}'])}\ttrain\t{i}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dev_capture(tmp_path, v5=True, limit=0):
    rng = np.random.default_rng(1)
    ids = [f"nqopen-{i:05d}" for i in range(N_DEV)]
    y = rng.integers(0, 2, N_DEV)
    arrays = {"row_ids": np.array(ids)}
    for layer in (13, 17, 21):
        for key in ("last", "prompt_last"):
            X = rng.normal(size=(N_DEV, 24))
            X[:, 2] += 1.2 * (2 * y - 1)
            arrays[f"{key}_{layer}"] = X
    run = tmp_path / "capture"
    run.mkdir()
    np.savez(run / "vectors_dev.npz", **arrays)
    (run / "summary.json").write_text(json.dumps({"v5_passed": v5, "limit": limit}))
    judge = tmp_path / "judgments.jsonl"
    judge.write_text(
        "\n".join(
            json.dumps({"row_id": r, "verdict": "correct" if v else "incorrect"})
            for r, v in zip(ids, y, strict=True)
        )
        + "\n"
    )
    return run, judge


def test_fit_writes_frozen_directions_once(tmp_path):
    table = tmp_path / "t.tsv"
    _table(table)
    run, judge = _dev_capture(tmp_path)
    out = tmp_path / "frozen.npz"
    args = [
        "fit",
        "--study-config",
        str(CONFIG),
        "--data-path",
        str(table),
        "--capture-run",
        str(run),
        "--dev-judge",
        str(judge),
        "--out",
        str(out),
    ]
    assert rcs.main(args) == 0
    arrays = np.load(out)
    meta = json.loads(out.with_suffix(".json").read_text())
    assert len(arrays.files) == 6 * 8 and set(meta["targets"]) == {
        f"{f}{layer}" for f in "aq" for layer in (13, 17, 21)
    }
    assert meta["targets"]["a17"]["dev_oof_auroc"] > 0.7
    assert meta["directions_sha256"]
    with pytest.raises(SystemExit):
        rcs.main(args)


def test_fit_refuses_failed_or_limited_capture(tmp_path):
    table = tmp_path / "t.tsv"
    _table(table)
    for name, v5, limit in (("bad", False, 0), ("limited", True, 20)):
        sub = tmp_path / name
        sub.mkdir()
        run, judge = _dev_capture(sub, v5=v5, limit=limit)
        with pytest.raises(SystemExit):
            rcs.main(
                [
                    "fit",
                    "--study-config",
                    str(CONFIG),
                    "--data-path",
                    str(table),
                    "--capture-run",
                    str(run),
                    "--dev-judge",
                    str(judge),
                    "--out",
                    str(sub / "f.npz"),
                ]
            )


def _write_runs(tmp_path, conds, ids):
    """Split the synthetic conditions into a primary run and a control run on disk."""
    runs = {"primary": tmp_path / "primary", "controls": tmp_path / "controls"}
    for run in runs.values():
        run.mkdir()
        (run / "sample.json").write_text(json.dumps({"row_ids": ids, "groups": []}))
    for name, c in conds.items():
        run = (
            runs["controls"]
            if "_shuffled_" in name or "_orthogonal_" in name or "_random" in name
            else runs["primary"]
        )
        recs = [
            {"row_id": r, "answer": a, "verdict": v}
            for r, a, v in zip(ids, c["answers"], c["verdicts"], strict=True)
        ]
        (run / f"answers_{name}.jsonl").write_text("\n".join(json.dumps(x) for x in recs) + "\n")
        side = [{"prompt": f"p{i}", "answer": a} for i, a in enumerate(c["unrelated"])]
        (run / f"unrelated_{name}.jsonl").write_text("\n".join(json.dumps(x) for x in side) + "\n")
    return [str(r) for r in runs.values() if any(r.glob("answers_*.jsonl"))]


def test_audit_then_analyze_end_to_end(tmp_path):
    cfg = cs.load_study_config(CONFIG)
    conds, groups = _synthetic(cfg, n=1500, strong="a17", with_controls=("a17",))
    # the table carries the groups; rows are nqopen-00000 ...
    n = 1500
    ids = [f"nqopen-{i:05d}" for i in range(n)]
    table = tmp_path / "t.tsv"
    lines = ["question\tgroup\tpossible_answers\tsource\tsource_index"]
    for i in range(n):
        lines.append(f"q {i}\t{groups[i]}\t{json.dumps([f'gold {i}'])}\ttrain\t{i}")
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    runs = _write_runs(tmp_path, conds, ids)
    audit_dir = tmp_path / "audit"
    assert (
        rcs.main(
            [
                "audit",
                "--study-config",
                str(CONFIG),
                "--data-path",
                str(table),
                "--out-dir",
                str(audit_dir),
                "--runs",
                *runs,
            ]
        )
        == 0
    )
    blind = json.loads((audit_dir / "causal-audit-steered-blind.json").read_text())
    key = json.loads((audit_dir / "causal-audit-steered-KEY.json").read_text())
    assert len(blind) == 40 and all(b["author_label"] is None for b in blind)
    assert all("verdict" not in json.dumps(b) and "condition" not in b for b in blind)
    assert all(
        not k["condition"].endswith("_x") and "target" in k["condition"] for k in key.values()
    )
    with pytest.raises(SystemExit):  # written once
        rcs.main(
            [
                "audit",
                "--study-config",
                str(CONFIG),
                "--data-path",
                str(table),
                "--out-dir",
                str(audit_dir),
                "--runs",
                *runs,
            ]
        )
    for b in blind:  # an author who agrees with the judge
        b["author_label"] = key[b["audit_id"]]["judge_verdict"]
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps(blind))
    out = tmp_path / "result.json"
    code = rcs.main(
        [
            "analyze",
            "--study-config",
            str(CONFIG),
            "--data-path",
            str(table),
            "--author-labels",
            str(labels),
            "--audit-key",
            str(audit_dir / "causal-audit-steered-KEY.json"),
            "--out",
            str(out),
            "--runs",
            *runs,
        ]
    )
    result = json.loads(out.read_text())
    assert code == 0 and result["n_rows"] == n
    assert set(result["targets"]) == {f"{f}{layer}" for f in "aq" for layer in (13, 17, 21)}
    assert result["targets"]["a17"]["controls"] is not None
    assert "D_alias_rule" in result["targets"]["a17"]
    with pytest.raises(SystemExit):  # the result file is never overwritten
        rcs.main(
            [
                "analyze",
                "--study-config",
                str(CONFIG),
                "--data-path",
                str(table),
                "--author-labels",
                str(labels),
                "--audit-key",
                str(audit_dir / "causal-audit-steered-KEY.json"),
                "--out",
                str(out),
                "--runs",
                *runs,
            ]
        )


def test_generate_guards_the_study_rows():
    args = Namespace(smoke=5, run_id="causal1-noop", dev_run=".", freeze_tag=None, draw=None)
    cfg = cs.load_study_config(CONFIG)
    with pytest.raises(SystemExit, match="smoke-"):
        rcs._study_ids(args, cfg)
    locked = Namespace(smoke=0, run_id="causal1-noop", dev_run=None, freeze_tag="", draw=None)
    with pytest.raises(SystemExit):  # no freeze tag, study rows stay locked
        rcs._study_ids(locked, cfg)


def test_select_rejects_unknown_conditions():
    cfg = cs.load_study_config(CONFIG)
    ok = Namespace(block="primary", target=None, only=["noop", "a17_target_p"])
    assert [c["name"] for c in rcs._select(cfg, ok)] == ["noop", "a17_target_p"]
    with pytest.raises(SystemExit):
        rcs._select(cfg, Namespace(block="primary", target=None, only=["nope"]))
    with pytest.raises(SystemExit):
        rcs._select(cfg, Namespace(block="controls", target=None, only=None))
    assert len(rcs._select(cfg, Namespace(block="controls", target="q13", only=None))) == 14


def test_config_paths_resolve_from_the_repository_root(tmp_path, monkeypatch):
    cfg = cs.load_study_config(CONFIG)
    monkeypatch.chdir(tmp_path)
    assert rcs._repo_file(cfg["study"]["unrelated_prompts"]).is_file()
    assert rcs._repo_file(str(tmp_path)) == tmp_path
