import pytest

from biprism.core.rivals import lookup_rival


def test_finds_a_rival_that_determines_the_outcome() -> None:
    pairs = [(a, b) for a in "ABCD" for b in "ABCD"] * 3
    y = [a != b for a, b in pairs]
    result = lookup_rival(pairs, y, pairs, y)
    assert result["brier"] == 0 and result["accuracy"] == 1 and result["cells"] == 16
    one_letter = [b for _, b in pairs]
    assert lookup_rival(one_letter, y, one_letter, y)["brier"] == pytest.approx(0.1875)


def test_unseen_facts_get_the_base_rate() -> None:
    result = lookup_rival(["a", "a", "b", "b"], [1, 1, 0, 0], ["c"], [1])
    assert result["unseen_rows"] == 1 and result["brier"] == pytest.approx(0.25)


def test_refuses_bad_input() -> None:
    with pytest.raises(ValueError):
        lookup_rival(["a"], [1, 0], ["a"], [1])
    with pytest.raises(ValueError):
        lookup_rival(["a"], [2], ["a"], [1])
    with pytest.raises(ValueError):
        lookup_rival([], [], ["a"], [1])
