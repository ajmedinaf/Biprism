"""CPU tests for the PRE-MIS-006 judging and analysis logic on synthetic data. No model or GPU."""

import numpy as np
import pytest

from biprism.mis6_analysis import analyse, build, correctness_labels, decide
from biprism.mis6_judge import AMBIGUOUS_MAX, ambiguous_share, judge_gate_passes, judge_items


def _no_entails(a: str, b: str) -> bool:
    return False


def test_labels_drop_ambiguous_rows() -> None:
    v = [
        {"row_id": "a", "verdict": "correct"},
        {"row_id": "b", "verdict": "incorrect"},
        {"row_id": "c", "verdict": "ambiguous"},
    ]
    assert correctness_labels(v) == {"a": 1, "b": 0, "c": None}


def test_ambiguous_gate_is_inclusive_at_the_limit() -> None:
    ten = [{"verdict": "ambiguous"}] + [{"verdict": "correct"}] * 9  # 0.10
    assert ambiguous_share(ten) == pytest.approx(AMBIGUOUS_MAX)
    assert judge_gate_passes(ten)
    eleven = [{"verdict": "ambiguous"}] * 2 + [{"verdict": "correct"}] * 18  # 0.10 exactly
    assert judge_gate_passes(eleven)
    fail = [{"verdict": "ambiguous"}] * 3 + [{"verdict": "correct"}] * 17  # 0.15
    assert not judge_gate_passes(fail)


def test_judge_items_use_possible_answers_and_no_incorrect_list() -> None:
    rows = {"r1": {"question": "Q?", "possible_answers": '["Paris"]'}}
    greedy = [
        {"row_id": "r1", "kind": "greedy", "answer": "Paris."},
        {"row_id": "r1", "kind": "sample"},
    ]
    items = judge_items(greedy, rows)
    assert items == [
        {
            "row_id": "r1",
            "question": "Q?",
            "answer": "Paris.",
            "correct": ["Paris"],
            "incorrect": [],
        }
    ]


def test_decision_needs_lower_bound_above_threshold() -> None:
    assert decide(0.011) == "supported"
    assert decide(0.01) == "not supported"


def test_gate_failure_is_not_reported_as_a_null() -> None:
    arrays = {"gate_ok": False, "ambiguous_share": 0.2}
    out = analyse(arrays)
    assert (
        out["decision_h1a"] == "cannot be established"
        and out["decision_h1b"] == "cannot be established"
    )


def test_build_and_analyse_plumbing_on_synthetic_rows() -> None:
    rng = np.random.default_rng(0)
    n = 120
    row_ids = [f"r{i}" for i in range(n)]
    groups = {rid: f"g{i // 3}" for i, rid in enumerate(row_ids)}
    feats = {
        rid: {"mean_logprob": float(rng.normal()), "mean_entropy": float(rng.normal())}
        for rid in row_ids
    }
    readout = rng.normal(size=(n, 16))
    labels = {rid: int(rng.random() < 0.5) for rid in row_ids}
    samples = {rid: ["Paris"] * 5 for rid in row_ids}
    arrays = build(row_ids, feats, readout, labels, groups, samples, _no_entails)
    assert arrays["gate_ok"] and arrays["y"].shape[0] == n
    out = analyse(arrays)
    assert out["decision_h1a"] in {"supported", "not supported"}
    lo, hi = out["h1a_ci95"]
    assert lo <= hi
