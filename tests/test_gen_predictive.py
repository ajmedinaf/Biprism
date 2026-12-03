import json

import numpy as np

from biprism import gen_predictive as gp


def _make_run(tmp_path, name, n, seed, signal, layers=(3, 5)):
    rng = np.random.default_rng(seed)
    run = tmp_path / name
    run.mkdir()
    y = rng.integers(0, 2, n)
    ids = [f"r{name}{i}" for i in range(n)]
    recs, ptrue, judge = [], [], []
    for i, rid in enumerate(ids):
        feats = {
            "n_answer_tokens": 3.0,
            "mean_logprob": float(rng.normal()),
            "min_logprob": float(rng.normal()),
            "mean_entropy": float(rng.normal()),
            "mean_margin": float(rng.normal()),
            "first_token_logprob": float(rng.normal()),
        }
        recs.append({"row_id": rid, "answer": f"a{i}", "features": feats})
        ptrue.append({"row_id": rid, "ptrue_logit": float(rng.normal())})
        judge.append({"row_id": rid, "verdict": "correct" if y[i] else "incorrect"})
    vec = {"row_ids": np.array(ids)}
    for layer in layers:
        base = rng.normal(size=(n, 6))
        base[:, 0] += signal * (2 * y - 1)
        vec[f"last_{layer}"] = base
        vec[f"prompt_last_{layer}"] = rng.normal(size=(n, 6))
    np.savez(run / "vectors.npz", **vec)
    for fname, items in (("answers", recs), ("ptrue", ptrue)):
        (run / f"{fname}.jsonl").write_text("\n".join(json.dumps(x) for x in items) + "\n")
    (run / "judgments.jsonl").write_text("\n".join(json.dumps(x) for x in judge) + "\n")
    rows = {rid: {"group": f"g{i % 8}", "question": f"q{i}"} for i, rid in enumerate(ids)}
    return run, rows


def test_build_layer_arrays_and_unit(tmp_path):
    dev_run, dev_rows = _make_run(tmp_path, "d", 240, 1, 2.0)
    ev_run, ev_rows = _make_run(tmp_path, "e", 240, 2, 2.0)
    rows = {**dev_rows, **ev_rows}
    dev = gp.build_layer_arrays(rows, dev_run, dev_run / "judgments.jsonl", 3)
    test = gp.build_layer_arrays(rows, ev_run, ev_run / "judgments.jsonl", 3)
    assert dev["internal"].shape == (240, 6) and dev["output"].shape == (240, 6)
    res = gp.predictive_unit(dev, test, None, 0.01, resamples=60, extra_level=0.05 / 2)
    assert res["primary_contrast_output_minus_fused_brier"]["estimate"] > 0
    assert "ci_low_extra" in res["primary_contrast_at_extra_level"]
    share = res["share_before_answer"]
    assert share["label"] in {"mostly before the answer", "mostly at answer time", "mixed"}
    assert "predictions" not in res


def test_empty_answers_are_excluded_and_counted(tmp_path):
    run, rows = _make_run(tmp_path, "d", 40, 3, 1.0)
    recs = [json.loads(x) for x in (run / "answers.jsonl").read_text().splitlines()]
    recs[0] = {"row_id": recs[0]["row_id"], "answer": "", "empty": True}
    (run / "answers.jsonl").write_text("\n".join(json.dumps(x) for x in recs) + "\n")
    out = gp.build_layer_arrays(rows, run, run / "judgments.jsonl", 5)
    assert out["excluded_empty"] == 1 and len(out["y"]) == 39


def test_analyse_model_primary_and_profile(tmp_path):
    dev_run, dev_rows = _make_run(tmp_path, "d", 240, 4, 2.0)
    ev_run, ev_rows = _make_run(tmp_path, "e", 240, 5, 2.0)
    out = gp.analyse_model(
        {**dev_rows, **ev_rows},
        str(dev_run),
        str(dev_run / "judgments.jsonl"),
        str(ev_run),
        str(ev_run / "judgments.jsonl"),
        [3, 5],
        3,
        0.01,
        40,
        2,
    )
    assert out["primary_layer"] == 3 and set(out["units"]) == {"3", "5"}
    assert out["depth_profile"]["bonferroni_level"] == 0.025
