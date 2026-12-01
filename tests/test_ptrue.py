import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from biprism.ptrue import build_prompt, ptrue_scores  # noqa: E402
from tests.test_baseline import encode, tiny_model  # noqa: E402


def test_prompt_has_question_and_answer():
    p = build_prompt("Why?", "Because.")
    assert "Question: Why?" in p and "Proposed answer: Because." in p


def test_scores_are_finite_and_repeatable():
    model = tiny_model()
    items = [
        {"row_id": "a", "question": "q one", "answer": "x"},
        {"row_id": "b", "question": "q", "answer": "y"},
    ]
    first = ptrue_scores(model, encode, 5, 6, items)
    second = ptrue_scores(model, encode, 5, 6, items)
    assert first == second
    assert all(abs(r["ptrue_logit"]) < 1e6 for r in first)
    assert [r["row_id"] for r in first] == ["a", "b"]
