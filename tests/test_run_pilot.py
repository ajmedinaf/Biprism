import json

import numpy as np

from biprism.run_pilot import cmd_analyze, generation_note, grade_rows, main


def _csv(tmp_path):
    lines = ["problem,answer,topic"]
    for i in range(80):
        lines.append(f"q{i},ans{i},t{i % 10}")
    path = tmp_path / "s.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_split_command_writes_once(tmp_path):
    data = _csv(tmp_path)
    out = tmp_path / "split.json"
    args = ["split", "--dataset", "simpleqa", "--data-path", str(data), "--out", str(out)]
    assert main(args) == 0
    manifest = json.loads(out.read_text())
    assert len(manifest["development"]) + len(manifest["evaluation"]) == 80
    assert manifest["dataset"] == "simpleqa"


def test_grade_rows_and_adjudication():
    rows = [{"row_id": "a", "answer": "Paris"}, {"row_id": "b", "answer": "Rome"}]
    out = grade_rows("simpleqa", rows, {"a": "It is Paris", "b": "Milan"}, {"b": "correct"})
    assert out == {"a": "correct", "b": "correct"}


def test_analyze_end_to_end_on_synthetic_run(tmp_path):
    data = _csv(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    rng = np.random.default_rng(0)
    ids = [f"simpleqa-{i:04d}" for i in range(80)]
    with (run / "answers.jsonl").open("w") as handle:
        for i, rid in enumerate(ids):
            ok = i % 2 == 0
            feats = {
                "n_answer_tokens": 5.0,
                "mean_logprob": -1.0 + 0.5 * ok + rng.normal(0, 0.1),
                "min_logprob": -3.0 + rng.normal(0, 0.1),
                "mean_entropy": 1.0 + rng.normal(0, 0.1),
                "mean_margin": 1.0 + rng.normal(0, 0.1),
                "first_token_logprob": -1.0 + rng.normal(0, 0.1),
            }
            answer = f"ans{i}" if ok else "wrong"
            handle.write(json.dumps({"row_id": rid, "answer": answer, "features": feats}) + "\n")
    vec = rng.normal(size=(80, 16))
    np.savez(run / "vectors.npz", row_ids=np.array(ids), last=vec, mean=vec)

    class A:
        pass

    args = A()
    args.run, args.dataset, args.data_path = str(run), "simpleqa", str(data)
    args.out, args.adjudications, args.resamples = str(run / "analysis.json"), None, 50
    args.judge_labels, args.ptrue, args.text_baseline = None, None, False
    args.question_state = False
    assert cmd_analyze(args) == 0
    result = json.loads((run / "analysis.json").read_text())
    assert result["outcome_counts"]["correct"] == 40
    assert result["ladder"]["runs"][0]["table"]["output"]["auroc"] > 0.8


def test_analyze_with_ptrue_and_text_baseline(tmp_path):
    data = _csv(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    rng = np.random.default_rng(1)
    ids = [f"simpleqa-{i:04d}" for i in range(80)]
    with (run / "answers.jsonl").open("w") as handle, (tmp_path / "pt.jsonl").open("w") as pt:
        for i, rid in enumerate(ids):
            ok = i % 2 == 0
            feats = {
                "n_answer_tokens": 5.0,
                "mean_logprob": -1.0 + rng.normal(0, 0.1),
                "min_logprob": -3.0 + rng.normal(0, 0.1),
                "mean_entropy": 1.0 + rng.normal(0, 0.1),
                "mean_margin": 1.0 + rng.normal(0, 0.1),
                "first_token_logprob": -1.0 + rng.normal(0, 0.1),
            }
            answer = f"ans{i} fine" if ok else "wrong thing"
            handle.write(json.dumps({"row_id": rid, "answer": answer, "features": feats}) + "\n")
            pt.write(
                json.dumps({"row_id": rid, "ptrue_logit": float(ok) + rng.normal(0, 0.3)}) + "\n"
            )
    vec = rng.normal(size=(80, 16))
    np.savez(run / "vectors.npz", row_ids=np.array(ids), last=vec, mean=vec)

    class A:
        pass

    args = A()
    args.run, args.dataset, args.data_path = str(run), "simpleqa", str(data)
    args.out, args.adjudications, args.resamples = str(run / "a.json"), None, 30
    args.judge_labels, args.ptrue, args.text_baseline = None, str(tmp_path / "pt.jsonl"), True
    args.question_state = False
    assert cmd_analyze(args) == 0
    first = json.loads((run / "a.json").read_text())["ladder"]["runs"][0]
    assert first["output_includes_text_logit"] is True
    assert "text_only" in first["table"] and first["table"]["output"]["auroc"] > 0.8


def test_evaluate_refuses_without_freeze_tag(tmp_path):
    import pytest

    from biprism.run_pilot import _check_freeze

    with pytest.raises(SystemExit):
        _check_freeze("no-such-tag-xyz", tmp_path)


def test_build_arrays_excludes_only_ambiguous(tmp_path):
    from biprism.run_pilot import build_arrays

    data = _csv(tmp_path)
    from biprism.data import load_rows

    rows = {r["row_id"]: r for r in load_rows("simpleqa", data)}
    run = tmp_path / "r"
    run.mkdir()
    ids = [f"simpleqa-{i:04d}" for i in range(10)]
    feats = {
        "n_answer_tokens": 3.0,
        "mean_logprob": -1.0,
        "min_logprob": -2.0,
        "mean_entropy": 1.0,
        "mean_margin": 1.0,
        "first_token_logprob": -1.0,
    }
    with (run / "answers.jsonl").open("w") as h, (tmp_path / "j.jsonl").open("w") as j:
        with (tmp_path / "p.jsonl").open("w") as p:
            for i, rid in enumerate(ids):
                h.write(json.dumps({"row_id": rid, "answer": f"a{i}", "features": feats}) + "\n")
                verdict = "ambiguous" if i == 0 else ("correct" if i % 2 else "incorrect")
                j.write(json.dumps({"row_id": rid, "verdict": verdict}) + "\n")
                p.write(json.dumps({"row_id": rid, "ptrue_logit": 0.1 * i}) + "\n")
    vec = np.zeros((10, 4))
    np.savez(run / "vectors.npz", row_ids=np.array(ids), last=vec, mean=vec, prompt_last=vec)
    arrays = build_arrays("simpleqa", rows, run, tmp_path / "j.jsonl", tmp_path / "p.jsonl", {})
    assert arrays["excluded_ambiguous"] == 1 and len(arrays["y"]) == 9
    assert arrays["output"].shape == (9, 6) and arrays["question_state"].shape == (9, 4)
    arrays2 = build_arrays(
        "simpleqa", rows, run, tmp_path / "j.jsonl", tmp_path / "p.jsonl", {ids[0]: "correct"}
    )
    assert len(arrays2["y"]) == 10
    arrays3 = build_arrays(
        "simpleqa",
        rows,
        run,
        tmp_path / "j.jsonl",
        tmp_path / "p.jsonl",
        {},
        ambiguous_as_incorrect=True,
    )
    assert len(arrays3["y"]) == 10 and arrays3["excluded_ambiguous"] == 0
    assert arrays3["y"].sum() == arrays["y"].sum()


def test_generate_on_the_evaluation_side_needs_a_real_freeze_tag():
    from types import SimpleNamespace

    import pytest

    from biprism.run_pilot import cmd_generate

    for tag in ("no-such-tag-xyz", None):
        with pytest.raises(SystemExit):
            cmd_generate(SimpleNamespace(side="evaluation", freeze_tag=tag))


def test_generation_note_names_the_side_that_was_generated():
    assert (
        generation_note(8000, "evaluation") == "8000 evaluation questions answered, greedy decoding"
    )
    assert (
        generation_note(1500, "development")
        == "1500 development questions answered, greedy decoding"
    )
