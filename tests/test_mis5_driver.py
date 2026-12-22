"""CPU smoke tests for the PRE-MIS-005 driver: array building and the analysis path. No GPU, no model."""

import numpy as np

from biprism.mis5_driver import LETTERS, build_arrays


def _answers(
    rid: str, group: str, a_letter: str, b_letter: str | None, c_letter: str, key: str
) -> list[dict]:
    base = {
        "row_id": rid,
        "key": key,
        "group": group,
        "question_tokens": 7,
        "n_gold": 1,
        "n_new_tokens": 2,
    }
    return [
        {**base, "condition": "A", "letter": a_letter},
        {**base, "condition": "B", "letter": b_letter},
        {**base, "condition": "C", "letter": c_letter},
    ]


def test_eligibility_is_a_and_c_correct_and_b_scorable() -> None:
    answers = []
    answers += _answers("r1", "g1", "B", "C", "B", "B")  # eligible, B' wrong
    answers += _answers("r2", "g1", "B", "B", "B", "B")  # eligible, B' correct
    answers += _answers("r3", "g2", "A", "B", "B", "B")  # A wrong: not eligible
    answers += _answers("r4", "g2", "B", None, "B", "B")  # B' unscorable: not eligible
    x = np.arange(4 * 3, dtype=np.float32).reshape(4, 3)
    out = build_arrays(answers, ["r1", "r2", "r3", "r4"], x, x + 1)
    assert out["row_ids"] == ["r1", "r2"]
    assert list(out["wrong"]) == [1, 0]
    assert list(out["key"]) == [LETTERS.index("B"), LETTERS.index("B")]
    assert out["m0"].shape == (2, 6)
    assert out["x_instructed"].shape == (2, 3)
    assert np.array_equal(out["x_neutral"], out["x_instructed"] + 1)


def test_unscorable_share_counts_none_letters_over_all_answers() -> None:
    answers = _answers("r1", "g1", "B", None, "B", "B") + _answers("r2", "g1", "B", "B", "B", "B")
    x = np.zeros((2, 3), dtype=np.float32)
    out = build_arrays(answers, ["r1", "r2"], x, x)
    assert out["unscorable_share"] == 1 / 6
