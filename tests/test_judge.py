import json

import pytest

from biprism.judge import agreement, build_prompt, parse_verdict, read_verdicts


def test_parse_verdict():
    assert parse_verdict("CORRECT") == "correct"
    assert parse_verdict("incorrect.") == "incorrect"
    assert parse_verdict("Unclear") == "ambiguous"
    assert parse_verdict("hmm maybe") == "ambiguous"


def test_prompt_contains_parts_and_limits_references():
    prompt = build_prompt("Q?", "A.", [f"c{i}" for i in range(9)], ["bad"])
    assert "Question: Q?" in prompt and "Model answer: A." in prompt
    assert "- c3" in prompt and "- c4" not in prompt


def test_agreement_known_numbers():
    manual = {"a": "correct", "b": "correct", "c": "incorrect", "d": "incorrect", "e": "ambiguous"}
    judged = {"a": "correct", "b": "incorrect", "c": "incorrect", "d": "incorrect", "e": "correct"}
    res = agreement(manual, judged)
    assert res["manual_decidable"] == 4 and res["agreement"] == 0.75
    assert res["cohen_kappa"] == pytest.approx(0.5)


def test_agreement_counts_unclear_rate():
    res = agreement({"a": "correct", "b": "incorrect"}, {"a": "ambiguous", "b": "incorrect"})
    assert res["judge_unclear_rate"] == 0.5


def test_read_verdicts(tmp_path):
    path = tmp_path / "j.jsonl"
    path.write_text(json.dumps({"row_id": "x", "verdict": "correct"}) + "\n")
    assert read_verdicts(path) == {"x": "correct"}
