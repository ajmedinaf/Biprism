import pytest

from biprism.data import DataError, duplicate_questions, load_rows, split_answers


def _write(tmp_path, text):
    path = tmp_path / "d.txt"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_simpleqa(tmp_path):
    path = _write(tmp_path, "problem,answer,topic\nWho?,Ada,Art\nWhat?,Bob,Music\n")
    rows = load_rows("simpleqa", path)
    assert [r["row_id"] for r in rows] == ["simpleqa-0000", "simpleqa-0001"]
    assert rows[0]["group"] == "Art"


def test_missing_column(tmp_path):
    with pytest.raises(DataError):
        load_rows("simpleqa", _write(tmp_path, "problem,answer\nx,y\n"))


def test_empty_group_rejected(tmp_path):
    with pytest.raises(DataError):
        load_rows("simpleqa", _write(tmp_path, "problem,answer,topic\nx,y,\n"))


def test_helpers():
    assert split_answers("a; b ;;c") == ["a", "b", "c"]
    rows = [{"question": "Why  X?"}, {"question": "why x?"}, {"question": "other"}]
    assert duplicate_questions(rows) == ["why x?"]
