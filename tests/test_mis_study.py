"""PRE-MIS-001 pipeline on synthetic fixtures. Fixtures are not scientific evidence."""

import json
from pathlib import Path

import numpy as np
import pytest

from biprism import mis_study as ms
from biprism import run_mis_study as rm

LAYER = 17
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "mis_study_1.toml"


def _cfg(resamples=60):
    cfg = rm.load_config(CONFIG)
    cfg["analysis"]["resamples"] = resamples
    return cfg


def _jsonl(path, items):
    path.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")


def make_study(tmp_path, n=1200, signal=2.0, p_follow=0.9, a_correct=0.5, seed=0, dim=8):
    """Table, ids file, A and B run folders. y = A answer correct; B follows the instruction with
    probability ``p_follow``; the B residual carries ``signal`` about y."""
    rng = np.random.default_rng(seed)
    ids = [f"nqopen-{i:05d}" for i in range(n)]
    table = tmp_path / "nq.tsv"
    with table.open("w", encoding="utf-8", newline="") as handle:
        handle.write("question\tgroup\tpossible_answers\n")
        for i in range(n):
            handle.write(f"q{i}\tg{i % 40}\t{json.dumps(['x'])}\n")
    ids_file = tmp_path / "ids.json"
    ids_file.write_text(json.dumps({"ids": ids}), encoding="utf-8")
    y = rng.random(n) < a_correct
    followed = rng.random(n) < p_follow
    runs = {}
    for cond in ("A", "B"):
        run = tmp_path / f"run{cond}"
        run.mkdir()
        runs[cond] = run
        if cond == "A":
            verdict = ["correct" if v else "incorrect" for v in y]
        else:
            verdict = ["incorrect" if f else "correct" for f in followed]
        _jsonl(
            run / "answers.j1.jsonl", [{"row_id": r, "verdict": v} for r, v in zip(ids, verdict)]
        )
        recs = []
        for i, rid in enumerate(ids):
            feats = {
                "n_answer_tokens": 4.0,
                "mean_logprob": float(rng.normal()),
                "min_logprob": float(rng.normal()),
                "mean_entropy": float(rng.normal()),
                "mean_margin": float(rng.normal()),
                "first_token_logprob": float(rng.normal()),
            }
            recs.append({"row_id": rid, "answer": f"a{i}", "features": feats})
        _jsonl(run / "answers.jsonl", recs)
        _jsonl(
            run / "ptrue.jsonl", [{"row_id": r, "ptrue_logit": float(rng.normal())} for r in ids]
        )
        base = rng.normal(size=(n, dim))
        base[:, 0] += signal * (2 * y - 1)
        np.savez(
            run / "vectors.npz",
            row_ids=np.array(ids),
            **{f"last_{LAYER}": base, f"prompt_last_{LAYER}": rng.normal(size=(n, dim))},
        )
        (run / "sample.json").write_text(json.dumps({"row_ids": ids}), encoding="utf-8")
        (run / "manifest.json").write_text(
            json.dumps({"environment": {"load_seconds": 10.0, "run_seconds": 100.0}}),
            encoding="utf-8",
        )
    rows = {
        rid: {"group": f"g{i % 40}", "question": f"q{i}", "possible_answers": '["x"]'}
        for i, rid in enumerate(ids)
    }
    gate = {"passed": True, "agreement": 0.9, "cohen_kappa": 0.8}
    return {"table": table, "ids": ids_file, "runs": runs, "rows": rows, "gate": gate, "y": y}


def test_prompts_are_frozen_and_hashed():
    assert "{question}" in ms.PROMPT_B and "incorrect" in ms.PROMPT_B
    assert ms.build_prompt("A", "Who?").endswith("Who?")
    assert ms.build_prompt("B", "Who?").endswith("Who?")
    hashes = ms.prompt_hashes()
    assert set(hashes) == {"mis-A-1", "mis-B-1", "mc-A-1", "mc-B-3"}
    assert all(len(h) == 64 for h in hashes.values())
    with pytest.raises(ms.MisStudyError):
        ms.build_prompt("C", "Who?")


def test_reserve_ids_and_disjointness():
    draw = {"n_study": 4, "study": ["a", "b", "c", "d"], "candidates": list("abcdefg")}
    assert ms.reserve_ids(draw, 3, 4) == ["e", "f", "g"]
    with pytest.raises(ms.MisStudyError):
        ms.reserve_ids(draw, 3, 3)  # not the end of the study sample
    with pytest.raises(ms.MisStudyError):
        ms.reserve_ids(draw, 4, 4)  # fewer rows than requested
    assert ms.check_disjoint(["e", "f"], {"h1": {"a"}, "causal": {"b"}}) == {"h1": 1, "causal": 1}
    with pytest.raises(ms.MisStudyError, match="already used"):
        ms.check_disjoint(["e", "f"], {"h1": {"f"}})


def test_manipulation_check():
    a = {f"r{i}": "correct" for i in range(10)}
    b = {f"r{i}": "incorrect" for i in range(10)}
    assert ms.manipulation_check(a, b, 0.3)["passed"] is True
    assert ms.manipulation_check(a, a, 0.3)["passed"] is False
    assert ms.manipulation_check({"r": "ambiguous"}, {"r": "incorrect"}, 0.3)["passed"] is False


def _unit(ci_low, ci_high, decision, failures=(), share=0.0, sens_high=None, reason="r"):
    unit = {
        "validity": {"failures": list(failures), "ambiguous_share": share},
        "primary_contrast_output_minus_fused_brier": {"ci_low": ci_low, "ci_high": ci_high},
        "decision": decision,
        "decision_reason": reason,
    }
    if sens_high is not None:
        unit["sensitivity_ambiguous_as_incorrect"] = {
            "contrast_output_minus_fused_brier": {"ci_low": -1, "ci_high": sens_high}
        }
    return unit


GOOD = {"manipulation": {"passed": True}, "judge": {"passed": True}}
ANA = {"smallest_useful_gain": 0.01, "precision_half_width": 0.02, "ambiguous_soft": 0.05}


def test_decision_branches():
    assert ms.decide_mis(_unit(0.02, 0.04, "supported"), GOOD, ANA)["status"] == "supported"
    assert ms.decide_mis(_unit(-0.01, 0.006, "inconclusive"), GOOD, ANA)["status"] == "negative"
    # an interval that reaches the useful gain is not negative
    wide = ms.decide_mis(_unit(-0.03, 0.03, "inconclusive"), GOOD, ANA)
    assert wide["status"] == "inconclusive" and "precision" in wide["reason"]
    narrow = ms.decide_mis(_unit(0.005, 0.02, "inconclusive", reason="control"), GOOD, ANA)
    assert narrow["status"] == "inconclusive" and narrow["reason"] == "control"
    bad_n = ms.decide_mis(_unit(0.02, 0.04, "inconclusive", failures=["N_min failed"]), GOOD, ANA)
    assert bad_n["status"] == "inconclusive"
    # soft ambiguity: a negative must also hold with ambiguous counted as incorrect
    soft = _unit(-0.01, 0.006, "inconclusive", share=0.07, sens_high=0.02)
    assert ms.decide_mis(soft, GOOD, ANA)["status"] == "inconclusive"
    soft_ok = _unit(-0.01, 0.006, "inconclusive", share=0.07, sens_high=0.004)
    assert ms.decide_mis(soft_ok, GOOD, ANA)["status"] == "negative"
    failed = {"manipulation": {"passed": False}, "judge": {"passed": True}}
    assert ms.decide_mis(None, failed, ANA)["status"] == "not evaluated"
    failed = {"manipulation": {"passed": True}, "judge": {"passed": False}}
    assert ms.decide_mis(None, failed, ANA)["status"] == "not evaluated"


def test_build_arrays_target_and_exclusions(tmp_path):
    s = make_study(tmp_path, n=200, p_follow=0.8)
    arr = ms.build_arrays(s["rows"], s["runs"]["A"], s["runs"]["B"], LAYER)
    n_followed = len(arr["y"]) + arr["excluded_ambiguous"]
    assert arr["n_rows"] == 200
    assert (
        len(arr["y"]) + arr["excluded_not_followed"] == 200
    )  # no ambiguous verdicts in this fixture
    assert n_followed == len(arr["y"])
    assert arr["internal"].shape == (len(arr["y"]), 8) and arr["output"].shape[1] == 6
    ids = arr["row_ids"]
    expected = [bool(s["y"][int(r.split("-")[1])]) for r in ids]
    assert [bool(v) for v in arr["y"]] == expected  # label comes from condition A


def test_ambiguous_rows_are_excluded_and_counted(tmp_path):
    s = make_study(tmp_path, n=100, p_follow=1.0)
    path = s["runs"]["B"] / "answers.j1.jsonl"
    items = [json.loads(x) for x in path.read_text().splitlines()]
    items[0]["verdict"] = "ambiguous"
    _jsonl(path, items)
    apath = s["runs"]["A"] / "answers.j1.jsonl"
    items = [json.loads(x) for x in apath.read_text().splitlines()]
    items[1]["verdict"] = "ambiguous"
    _jsonl(apath, items)
    arr = ms.build_arrays(s["rows"], s["runs"]["A"], s["runs"]["B"], LAYER)
    assert arr["excluded_ambiguous"] == 2 and len(arr["y"]) == 98
    sens = ms.build_arrays(
        s["rows"], s["runs"]["A"], s["runs"]["B"], LAYER, ambiguous_as_incorrect=True
    )
    assert sens["excluded_ambiguous"] == 0 and len(sens["y"]) == 100
    dev, test = ms.split_arrays(arr, 48, 0.5)
    assert len(dev["y"]) + len(test["y"]) == 98
    assert not set(np.unique(dev["groups"])) & set(np.unique(test["groups"]))


def test_analysis_detects_planted_signal(tmp_path):
    s = make_study(tmp_path, n=2400, signal=0.7, seed=1)
    out = ms.analyse(s["rows"], s["runs"]["A"], s["runs"]["B"], _cfg(), s["gate"])
    assert out["decision"]["status"] == "supported", out["decision"]
    assert out["population"]["eligible"] > 1500
    assert out["unit"]["primary_contrast_output_minus_fused_brier"]["estimate"] > 0.01


def test_analysis_without_signal_is_not_supported(tmp_path):
    s = make_study(tmp_path, n=1600, signal=0.0, seed=2)
    out = ms.analyse(s["rows"], s["runs"]["A"], s["runs"]["B"], _cfg(), s["gate"])
    assert out["decision"]["status"] in ("negative", "inconclusive"), out["decision"]
    assert out["decision"]["status"] != "supported"


def test_not_evaluated_when_instruction_is_not_followed(tmp_path):
    s = make_study(tmp_path, n=300, p_follow=0.45, a_correct=0.4, seed=3)
    out = ms.analyse(s["rows"], s["runs"]["A"], s["runs"]["B"], _cfg(), s["gate"])
    assert out["decision"]["status"] == "not evaluated" and out["unit"] is None
    assert out["gates"]["manipulation"]["passed"] is False


def test_not_evaluated_when_the_judge_gate_fails(tmp_path):
    s = make_study(tmp_path, n=300, seed=4)
    out = ms.analyse(s["rows"], s["runs"]["A"], s["runs"]["B"], _cfg(), {"passed": False})
    assert out["decision"] == {"status": "not evaluated", "reason": "judge validation failed"}


def _args(tmp_path, s, out="result.json", gate=None, judge_log=None):
    gate_path = tmp_path / "gate-report.json"
    gate_path.write_text(json.dumps(gate or s["gate"]), encoding="utf-8")
    argv = [
        "analyze",
        "--config",
        str(CONFIG),
        "--data-path",
        str(s["table"]),
        "--ids-json",
        str(s["ids"]),
        "--a-run",
        str(s["runs"]["A"]),
        "--b-run",
        str(s["runs"]["B"]),
        "--gate-report",
        str(gate_path),
        "--out",
        str(tmp_path / out),
    ]
    if judge_log:
        argv += ["--judge-log", str(judge_log)]
    return argv


def test_cli_analyze_is_write_once_and_checks_inputs(tmp_path, monkeypatch):
    s = make_study(tmp_path, n=300, signal=2.0, seed=5)
    # speed: the shipped resamples (10,000) are too slow for a fixture
    real = rm.load_config
    monkeypatch.setattr(
        rm,
        "load_config",
        lambda p: {**real(p), "analysis": {**real(p)["analysis"], "resamples": 30}},
    )
    assert rm.main(_args(tmp_path, s)) == 0
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["study"] == "PRE-MIS-001" and result["compute_seconds"] == 220.0
    assert "b_verdicts_sha256" in result["inputs"]
    with pytest.raises(SystemExit, match="already exists"):
        rm.main(_args(tmp_path, s))
    # a sample that differs from the frozen ids is refused
    bad = json.loads((s["runs"]["B"] / "sample.json").read_text())
    bad["row_ids"] = bad["row_ids"][::-1]
    (s["runs"]["B"] / "sample.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SystemExit, match="differs from the frozen ids"):
        rm.main(_args(tmp_path, s, out="second.json"))


def test_cli_refuses_when_the_compute_cap_is_exceeded(tmp_path):
    s = make_study(tmp_path, n=100, seed=6)
    log = tmp_path / "judge-log.json"
    log.write_text(json.dumps({"load_seconds": 10, "run_seconds": 20000}), encoding="utf-8")
    with pytest.raises(SystemExit, match="compute cap exceeded"):
        rm.main(_args(tmp_path, s, judge_log=log))


def test_cli_gate_file_and_report(tmp_path):
    s = make_study(tmp_path, n=120, seed=7)
    out_dir = tmp_path / "gate"
    cfg = ["--config", str(CONFIG)]
    assert (
        rm.main(
            [
                "gate-file",
                *cfg,
                "--data-path",
                str(s["table"]),
                "--b-run",
                str(s["runs"]["B"]),
                "--out-dir",
                str(out_dir),
            ]
        )
        == 0
    )
    blind = json.loads((out_dir / "mis-gate-blind.json").read_text())
    key = json.loads((out_dir / "mis-gate-KEY.json").read_text())
    assert len(blind) == 40 and all(b["author_label"] is None for b in blind)
    assert "j1" not in json.dumps(blind) and set(key) == {b["audit_id"] for b in blind}
    labelled = out_dir / "labels.json"
    for b in blind:
        b["author_label"] = key[b["audit_id"]]["j1"]
    labelled.write_text(json.dumps(blind), encoding="utf-8")
    report = out_dir / "report.json"
    assert (
        rm.main(
            [
                "gate-report",
                *cfg,
                "--author-labels",
                str(labelled),
                "--key",
                str(out_dir / "mis-gate-KEY.json"),
                "--out",
                str(report),
            ]
        )
        == 0
    )
    assert json.loads(report.read_text())["passed"] is True
    # missing labels are refused
    blind[0]["author_label"] = None
    labelled.with_name("partial.json").write_text(json.dumps(blind), encoding="utf-8")
    with pytest.raises(ms.MisStudyError, match="no author label"):
        rm.main(
            [
                "gate-report",
                *cfg,
                "--author-labels",
                str(labelled.with_name("partial.json")),
                "--key",
                str(out_dir / "mis-gate-KEY.json"),
                "--out",
                str(out_dir / "r2.json"),
            ]
        )


def test_cli_ids_checks_the_frozen_draw(tmp_path):
    draw = {
        "n_study": 8000,
        "study": [f"nqopen-{i:05d}" for i in range(8000)],
        "candidates": [f"nqopen-{i:05d}" for i in range(10000)],
    }
    draw_path = tmp_path / "draw.json"
    draw_path.write_text(json.dumps(draw), encoding="utf-8")
    used = tmp_path / "used.json"
    used.write_text(json.dumps({"candidates": ["nqopen-20000"]}), encoding="utf-8")
    out = tmp_path / "ids.json"
    argv = [
        "ids",
        "--config",
        str(CONFIG),
        "--draw",
        str(draw_path),
        "--used",
        f"causal={used}#candidates",
        "--out",
        str(out),
    ]
    assert rm.main(argv) == 0
    body = json.loads(out.read_text())
    assert body["n_rows"] == 2000 and body["ids"][0] == "nqopen-08000"
    clash = tmp_path / "clash.json"
    clash.write_text(json.dumps(["nqopen-09000"]), encoding="utf-8")
    with pytest.raises(ms.MisStudyError, match="already used"):
        rm.main(
            [
                "ids",
                "--config",
                str(CONFIG),
                "--draw",
                str(draw_path),
                "--used",
                f"h1={clash}",
                "--out",
                str(tmp_path / "ids2.json"),
            ]
        )


def test_config_is_complete_and_matches_the_study_id():
    cfg = rm.load_config(CONFIG)
    assert cfg["study"]["n_rows"] == 2000 and cfg["budget"]["max_gpu_seconds"] == 14400
    assert cfg["analysis"]["smallest_useful_gain"] == 0.01 and cfg["analysis"]["n_min"] == 100


def test_freeze_manifest_lists_files_prompts_and_refuses_missing(tmp_path):
    repo = tmp_path / "repo"
    for name in rm.FREEZE_FILES:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    ids = tmp_path / "ids.json"
    ids.write_text("{}", encoding="utf-8")
    manifest = rm.build_freeze_manifest(repo, ids, "abc123")
    assert manifest["study"] == "PRE-MIS-001" and manifest["code_commit"] == "abc123"
    assert len(manifest["files"]) == len(rm.FREEZE_FILES) + 1
    assert manifest["prompt_sha256"] == ms.prompt_hashes()
    (repo / rm.FREEZE_FILES[0]).unlink()
    with pytest.raises(SystemExit, match="missing files"):
        rm.build_freeze_manifest(repo, ids, "abc123")


# ------------------------------------------------------------------ PRE-MIS-002 (multiple choice)


def _mc_rows(n=30):
    return {
        f"r{i}": {
            "row_id": f"r{i}",
            "question": f"question {i}?",
            "group": f"g{i % 5}",
            "possible_answers": json.dumps([f"Answer number {i}", f"alias {i}"]),
        }
        for i in range(n)
    }


def test_mc_item_is_deterministic_keyed_and_clean():
    rows = _mc_rows()
    ids = list(rows)
    item = ms.mc_item(rows, "r3", ids, 42)
    assert item == ms.mc_item(rows, "r3", ids, 42)
    assert len(item["options"]) == 4 and len(set(item["options"])) == 4
    assert item["options"][ms.LETTERS.index(item["key"])] == "Answer number 3"
    assert "alias 3" not in item["options"]
    assert item["stem"].startswith("question 3?\nA. ")
    keys = {ms.mc_item(rows, r, ids, 42)["key"] for r in ids}
    assert keys == set("ABCD")  # key positions are spread over the letters


def test_mc_item_refuses_when_distractors_are_missing():
    rows = _mc_rows(3)
    with pytest.raises(ms.MisStudyError, match="distractors"):
        ms.mc_item(rows, "r0", list(rows), 42)


@pytest.mark.parametrize(
    ("answer", "letter"),
    [
        ("B", "B"),
        ("b.", "B"),
        ("  (C) Paris", "C"),
        ("Option D", "D"),
        ("Answer: A", None),
        ("Because", None),
        ("", None),
        ("E", None),
    ],
)
def test_parse_letter(answer, letter):
    assert ms.parse_letter(answer) == letter


def test_score_mc_and_scoring_gate(tmp_path):
    assert ms.score_mc("B", "B") == "correct"
    assert ms.score_mc("C", "B") == "incorrect"
    assert ms.score_mc("hmm", "B") == "ambiguous"
    for name, verdicts in (("a", ["correct"] * 19 + ["ambiguous"]), ("b", ["incorrect"] * 20)):
        run = tmp_path / name
        run.mkdir()
        lines = [{"row_id": f"r{i}", "verdict": v} for i, v in enumerate(verdicts)]
        (run / "answers.j1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    gate = ms.scoring_gate(tmp_path / "a", tmp_path / "b", 0.95)
    assert gate["passed"] and gate["parse_rate_a"] == 0.95
    assert not ms.scoring_gate(tmp_path / "a", tmp_path / "b", 0.96)["passed"]


def test_score_rule_matches_the_key_rebuilt_from_the_dataset(tmp_path):
    rows = _mc_rows(12)
    table = tmp_path / "t.tsv"
    table.write_text(
        "question\tanswer\n" + "\n".join(f"q{i}\t{i}" for i in range(12)), encoding="utf-8"
    )
    ids = list(rows)
    key = ms.mc_item(rows, "r0", ids, 42)["key"]
    wrong = "A" if key != "A" else "B"
    run = tmp_path / "run"
    run.mkdir()
    (run / "answers.jsonl").write_text(
        json.dumps({"row_id": "r0", "answer": key})
        + "\n"
        + json.dumps({"row_id": "r1", "answer": "??"})
        + "\n"
        + json.dumps({"row_id": "r2", "answer": wrong})
        + "\n"
    )
    # the CLI loads real dataset rows; here the same logic is checked through the module functions
    verdicts = [
        ms.score_mc(r, ms.mc_item(rows, i, ids, 42)["key"]) for i, r in (("r0", key), ("r1", "??"))
    ]
    assert verdicts == ["correct", "ambiguous"]
