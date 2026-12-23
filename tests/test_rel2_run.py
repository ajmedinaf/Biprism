"""PRE-REL-002 data and outcome rule on invented rows. No dataset text."""

import json

import pytest

from biprism import rel2_run as r


def _item(n, value, aliases=(), kind="WikipediaEntity", entity="", question=None):
    return {
        "question_id": f"x_{n}",
        "question": question or f"Invented question number {n}?",
        "question_source": "s",
        "answer": {
            "type": kind,
            "value": value,
            "aliases": list(aliases),
            "normalized_value": value.lower(),
            "normalized_matched_wiki_entity_name": entity,
        },
    }


def _row(*names):
    return {"possible_answers": json.dumps(names)}


def test_rows_are_unique_entities_with_opaque_groups() -> None:
    rows = r.build_rows(
        [
            _item(1, "Ada Lovelace", ["The"], entity="ada lovelace"),
            _item(1, "Ada Lovelace", entity="ada lovelace"),  # same question, other page
            _item(2, "Lovelace", entity="ada lovelace"),
            _item(3, "12", kind="Numerical"),
            _item(4, "Madrid", question="Twice?"),
            _item(5, "Paris", question="twice?"),
        ]
    )
    assert set(rows) == {"triviaqa-x_1", "triviaqa-x_2"}
    assert rows["triviaqa-x_1"]["group"] == rows["triviaqa-x_2"]["group"]
    assert rows["triviaqa-x_1"]["group"].startswith("g0")
    assert json.loads(rows["triviaqa-x_1"]["possible_answers"]) == ["Ada Lovelace"]


@pytest.mark.parametrize(
    ("answer", "names", "expected"),
    [
        ("It was Ada Lovelace.", ("Ada Lovelace",), True),
        ("Countess of Lovelace", ("Ada Lovelace", "Countess of Lovelace"), True),
        ("Lovelace", ("Ada Lovelace",), True),
        ("US", ("United States", "The US"), True),
        ("He told us nothing", ("United States", "The US"), False),
        ("Spain", ("Madrid", "Madrid, Spain"), False),
        ("saint", ("Saint Lucia",), False),
        ("I do not know", ("Ada Lovelace",), False),
    ],
)
def test_grade(answer, names, expected) -> None:
    assert r.grade(_row(*names), answer) is expected


def test_main_sample_avoids_the_pilot(monkeypatch) -> None:
    monkeypatch.setattr(r, "PILOT_ITEMS", 5)
    monkeypatch.setattr(r, "N_ITEMS", 30)
    rows = r.build_rows([_item(i, f"Name{i % 40}") for i in range(80)])
    pilot, main = r.pilot_ids(rows), r.draw_ids(rows)
    assert not {rows[i]["group"] for i in pilot} & {rows[i]["group"] for i in main}
    assert len(set(main)) == 30


def test_main_study_refuses_to_start_without_a_freeze(tmp_path) -> None:
    for command in ("draw", "shard"):
        with pytest.raises(SystemExit, match="not frozen"):
            r.main([command, "--lab-root", str(tmp_path), "--index", "0"])
