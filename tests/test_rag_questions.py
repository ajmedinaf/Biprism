"""Question builder and answer equivalence of PRE-RAG-001: no model, no network."""

import json
from pathlib import Path

import pytest

from biprism.rag.draw import withhold
from biprism.rag.nli import answer_equivalence
from biprism.rag.questions import answered_elsewhere, problem, read_authored, select
from biprism.rag.store import read_jsonl, sha256
from biprism.rag.text_es import normalize_es
from biprism.runner.config import RunnerError

FIXTURES = Path(__file__).parents[1] / "fixtures" / "pre-rag-001"
TEXT = "El recurso se presentará en el plazo de un mes desde la notificación, ante dicho órgano."


def _slot(number=1, name="TRAIN", rank=0, text=TEXT, group="g1"):
    passage = {
        "passage_id": f"p{number}",
        "corpus": "A",
        "source": "BOE-A-2015-10565",
        "group": group,
        "title": "Ley 39/2015",
        "text": text,
    }
    return {"slot": number, "set": name, "rank": rank, "passage": passage, "excerpt": text}


@pytest.mark.parametrize(
    "stem, answer, expected",
    [
        ("en qué plazo se presenta el recurso", "un mes", None),
        ("en qué plazo se presenta el recurso", "dos meses", "answer is not a literal span"),
        ("en qué plazo se presenta ese recurso", "un mes", "refers to text the reader cannot see"),
        ("ante quién se presenta", "ante dicho órgano", "refers to text the reader cannot see"),
        ("si es un mes el plazo", "un mes", "question contains the answer"),
        ("qué " + "largo " * 40, "un mes", "question length"),
    ],
)
def test_problem(stem, answer, expected):
    assert problem(stem, answer, _slot()) == expected


def test_authored_lines_and_discards(tmp_path):
    (tmp_path / "a00.txt").write_text("1|qué plazo hay|un mes\n2|x|x\n", encoding="utf-8")
    assert read_authored(tmp_path) == {1: ("qué plazo hay", "un mes")}
    (tmp_path / "a01.txt").write_text("1|otra|cosa\n", encoding="utf-8")
    with pytest.raises(RunnerError):
        read_authored(tmp_path)


def test_a_near_duplicate_is_removed_from_train_and_never_from_test():
    slots = [_slot(1, "TRAIN"), _slot(2, "TEST-B", group="g2")]
    stem = "en qué plazo se presenta el recurso administrativo"
    rows, dropped = select(slots, {1: (stem, "un mes"), 2: (stem + " ordinario", "un mes")})
    assert [r["set"] for r in rows] == ["TEST-B"]
    assert dropped["near duplicate of a test question"] == 1


def test_a_group_answered_elsewhere_is_never_withheld():
    base = {"corpus": "A", "question": "Según la ley, ¿en qué plazo se presenta el recurso?"}
    rows = [{**base, "group": f"g{i}", "set": "TRAIN", "answer": "un mes"} for i in range(1, 5)]
    twin = "Según la ley, el recurso se presenta en el plazo de un mes."
    corpora = {"A": [{"group": "other", "title": "Ley", "text": twin}]}
    assert answered_elsewhere(rows, corpora) == {"g1", "g2", "g3", "g4"}
    away = withhold(rows, blocked={"g1", "g2", "g3"})
    assert away == {"g4"}


@pytest.mark.parametrize(
    "forward, backward, same",
    [
        ("entailment", "entailment", True),
        ("entailment", "neutral", True),
        ("neutral", "neutral", False),
        ("entailment", "contradiction", False),
    ],
)
def test_equivalence_is_the_non_strict_criterion(forward, backward, same):
    relation = {("a b", "c d"): forward, ("c d", "a b"): backward}
    assert answer_equivalence(lambda x, y: relation[x, y])("a b", "c d") is same


def test_abstention_is_never_equivalent_to_an_answer():
    same = answer_equivalence(lambda a, b: "entailment")
    assert not same("NO CONSTA.", "Un mes.")
    assert same("NO CONSTA.", "No consta")


def test_frozen_questions_are_disjoint_and_anchored():
    rows = [r for path in sorted(FIXTURES.glob("*/questions.jsonl")) for r in read_jsonl(path)]
    assert all(r["answer"] in r["excerpt"] for r in rows)
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({normalize_es(r["question"]) for r in rows}) == len(rows)
    sets: dict[str, set[str]] = {}
    for r in rows:
        sets.setdefault(r["group"], set()).add(r["set"])
    assert all(len(names) == 1 for names in sets.values())
    share = {}
    for r in rows:
        share.setdefault(r["set"], []).append(r["withheld"])
    assert all(0.24 <= sum(v) / len(v) <= 0.27 for v in share.values()), json.dumps(
        {k: sum(v) / len(v) for k, v in share.items()}
    )


def test_frozen_files_match_the_manifest():
    root = FIXTURES.parents[1]
    path = root / "docs/preregistration/PRE-RAG-001-freeze.json"
    frozen = json.loads(path.read_text(encoding="utf-8"))
    for entry in (frozen["protocol"], frozen["config"], *frozen["code"], *frozen["questions"]):
        assert sha256(root / entry["path"]) == entry["sha256"], entry["path"]


def test_published_results_match_the_record():
    folder = FIXTURES.parents[1] / "docs/validation"
    record = (folder / "pre-rag-001-result.md").read_text(encoding="utf-8")
    names = ("analysis-first.json", "analysis-final.json", "blind-labels.jsonl")
    for name in names:
        assert sha256(folder / f"pre-rag-001-{name}") in record, name
    final = json.loads((folder / "pre-rag-001-analysis-final.json").read_text(encoding="utf-8"))
    assert final["decision"]["verdict"] == "INCONCLUSIVE"
