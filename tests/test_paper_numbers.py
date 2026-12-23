"""The paper, the forum post and the README may only state numbers that the result files hold."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_numbers", ROOT / "paper" / "check_numbers.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
PHRASES = check.claims() + check.constant_phrases()


@pytest.mark.parametrize("name", check.DOCUMENTS)
def test_every_number_is_traced(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    assert "@@" not in text
    assert check.uncovered(text, PHRASES) == []


def test_a_changed_digit_is_caught() -> None:
    good = "gain of 0.1260 (0.1178 to 0.1339)"
    assert check.uncovered(good, PHRASES) == []
    assert check.uncovered(good.replace("0.1339", "0.1338"), PHRASES)
    assert check.uncovered("a gain of 0.4242", PHRASES)
    assert check.uncovered(r"gain of $0.1261$", PHRASES)


def test_constant_sources_exist() -> None:
    assert check.stale_constants() == []
