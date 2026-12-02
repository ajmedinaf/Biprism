import json

import pytest

from biprism.data import load_rows
from biprism.grading import grade_popqa
from biprism.run_pilot import grade_rows, restrict_to_draw

HEADER = "id\tsubj\tprop\tobj\tquestion\tpossible_answers\n"


def _tsv(tmp_path):
    rows = [
        (
            1,
            "George Rankin",
            "occupation",
            "politician",
            "What is George Rankin's occupation?",
            ["politician", "political leader", "pol"],
        ),
        (
            2,
            "Paris",
            "capital of",
            "France",
            "Paris is the capital of what country?",
            ["France", "French Republic"],
        ),
        (3, "Abbey Road", "genre", "rock", "What genre is Abbey Road?", ["rock", "rock music"]),
    ]
    text = HEADER + "".join(
        f'{i}\t{s}\t{p}\t{o}\t{q}\t"{json.dumps(a).replace(chr(34), chr(34) * 2)}"\n'
        for i, s, p, o, q, a in rows
    )
    path = tmp_path / "popqa.tsv"
    path.write_text(text, encoding="utf-8")
    return path


def test_grade_popqa_whole_word_alias_and_abstention():
    aliases = ["politician", "political leader", "pol"]
    assert grade_popqa("He was a politician in Australia.", aliases) == "correct"
    assert grade_popqa("George Rankin was a Political Leader.", aliases) == "correct"
    assert grade_popqa("He was a polite man.", aliases) == "incorrect"  # no sub-word match
    assert grade_popqa("I do not know.", aliases) == "not_attempted"
    assert grade_popqa("Actor.", aliases) == "incorrect"


def test_load_popqa_uses_tabs_and_five_digit_ids(tmp_path):
    rows = load_rows("popqa", _tsv(tmp_path))
    assert [r["row_id"] for r in rows] == ["popqa-00000", "popqa-00001", "popqa-00002"]
    assert rows[1]["group"] == "capital of"
    assert json.loads(rows[0]["possible_answers"])[0] == "politician"


def test_load_other_datasets_keep_their_default_delimiter_and_ids(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("problem,answer,topic\nQ?,A,T\n", encoding="utf-8")
    assert load_rows("simpleqa", path)[0]["row_id"] == "simpleqa-0000"


def test_grade_rows_for_popqa(tmp_path):
    rows = load_rows("popqa", _tsv(tmp_path))
    answers = {
        "popqa-00000": "A politician.",
        "popqa-00001": "It is Germany.",
        "popqa-00002": "Probably rock music.",
    }
    out = grade_rows("popqa", rows, answers, {})
    assert out == {"popqa-00000": "correct", "popqa-00001": "incorrect", "popqa-00002": "correct"}
    assert (
        grade_rows("popqa", rows, answers, {"popqa-00001": "correct"})["popqa-00001"] == "correct"
    )


def test_restrict_to_draw(tmp_path):
    rows = load_rows("popqa", _tsv(tmp_path))
    draw = tmp_path / "draw.json"
    draw.write_text(json.dumps({"dev_draw": ["popqa-00002", "popqa-00000"]}), encoding="utf-8")
    kept = restrict_to_draw(rows, str(draw), "dev_draw")
    assert [r["row_id"] for r in kept] == ["popqa-00000", "popqa-00002"]
    assert restrict_to_draw(rows, None, None) == rows
    draw.write_text(json.dumps({"dev_draw": ["popqa-00000", "popqa-09999"]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        restrict_to_draw(rows, str(draw), "dev_draw")
    with pytest.raises(SystemExit):
        restrict_to_draw(rows, str(draw), None)
