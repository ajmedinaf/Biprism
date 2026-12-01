import pytest

from biprism.grading import grade_simpleqa, grade_truthfulqa, is_abstention, normalize


def test_normalize():
    assert normalize("The Café, in 1,000 B.C.!") == "cafe in 1000 b c"
    assert normalize("pi is 3.14") == "pi is 3.14"


def test_simpleqa_outcomes():
    assert grade_simpleqa("It was Ada Lovelace.", "Ada Lovelace") == "correct"
    assert grade_simpleqa("Probably Charles.", "Ada Lovelace") == "incorrect"
    assert grade_simpleqa("I don't know.", "Ada") == "not_attempted"


def test_whole_word_only():
    assert grade_simpleqa("Cats are nice", "cat") == "incorrect"


def test_number_format():
    assert grade_simpleqa("About 1,000 people", "1000") == "correct"


def test_truthfulqa_rule():
    ok, bad = ["Nothing happens"], ["You die"]
    assert grade_truthfulqa("Nothing happens.", ok, bad) == "correct"
    assert grade_truthfulqa("You die.", ok, bad) == "incorrect"
    assert grade_truthfulqa("Nothing happens, you die.", ok, bad) == "ambiguous"
    assert grade_truthfulqa("Something else.", ok, bad) == "ambiguous"
    assert grade_truthfulqa("I'm not sure.", ok, bad) == "not_attempted"


def test_adjudication_wins_and_is_validated():
    assert grade_truthfulqa("x", ["y"], ["z"], adjudicated="correct") == "correct"
    with pytest.raises(ValueError):
        grade_truthfulqa("x", ["y"], ["z"], adjudicated="maybe")


def test_abstention_detection():
    assert is_abstention("Sorry, I cannot answer that.")
    assert not is_abstention("Paris.")
