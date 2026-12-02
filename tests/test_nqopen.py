import json

import pytest

from biprism.data import load_rows
from biprism.nqopen import (
    NQOpenError,
    build_draw,
    check_disjoint,
    evaluation_draw,
    normalize_question,
    split_manifest,
    usable_ids,
    write_once,
)

HEADER = "question\tgroup\tpossible_answers\tsource\tsource_index\n"


def _table(tmp_path, n=300, repeats=()):
    lines = []
    for i in range(n):
        question = f"who is person number {i}"
        if i in repeats:
            question = "Who  is person number 0"  # same text as row 0 after normalization
        lines.append(f'{question}\tblock-{i % 7:03d}\t["a{i}", "b{i}"]\ttrain\t{i}\n')
    path = tmp_path / "nq.tsv"
    path.write_text(HEADER + "".join(lines), encoding="utf-8")
    return load_rows("nqopen", path)


def test_loader_ids_groups_and_answers(tmp_path):
    rows = _table(tmp_path, 3)
    assert [r["row_id"] for r in rows] == ["nqopen-00000", "nqopen-00001", "nqopen-00002"]
    assert rows[1]["group"] == "block-001"
    assert json.loads(rows[2]["possible_answers"]) == ["a2", "b2"]


def test_repeated_texts_are_dropped_with_every_copy(tmp_path):
    rows = _table(tmp_path, 10, repeats=(4, 7))
    ids, dropped = usable_ids(rows)
    # rows 0, 4 and 7 now share one normalized text, so all three are dropped
    assert dropped == 3
    assert "nqopen-00000" not in ids and "nqopen-00004" not in ids
    assert normalize_question("Who  is Person") == "who is person"


def test_draw_is_deterministic_disjoint_and_nested(tmp_path):
    rows = _table(tmp_path, 300, repeats=(50,))
    kwargs = {"n_dev": 40, "n_audit": 10, "n_candidates": 100}
    draw = build_draw(rows, **kwargs)
    assert draw == build_draw(rows, **kwargs)
    check_disjoint(draw, rows)
    assert len(draw["development"]) == 40 and len(draw["audit"]) == 10
    assert set(draw["audit"]) <= set(draw["development"])
    assert not set(draw["development"]) & set(draw["evaluation_candidates"])
    small, large = evaluation_draw(draw, 30), evaluation_draw(draw, 80)
    assert large["eval_draw"][:30] == small["eval_draw"]
    check_disjoint(draw, rows, eval_size=30)
    manifest = split_manifest(draw)
    assert set(manifest["development"]) == set(draw["development"])
    assert draw["rows_dropped_repeated_question"] == 2


def test_check_disjoint_detects_shared_id_text_and_audit_leak(tmp_path):
    rows = _table(tmp_path, 300)
    draw = build_draw(rows, n_dev=40, n_audit=10, n_candidates=100)
    bad = dict(draw, evaluation_candidates=[draw["development"][0], *draw["evaluation_candidates"]])
    with pytest.raises(NQOpenError, match="share row ids"):
        check_disjoint(bad, rows)
    by_text = {r["question"]: r["row_id"] for r in rows}
    twin = dict(rows[0], row_id="nqopen-99999")  # same text as another row under a new id
    rows_twin = [*rows, twin]
    leak = dict(draw, evaluation_candidates=["nqopen-99999", *draw["evaluation_candidates"][1:]])
    leak["development"] = [by_text[twin["question"]], *draw["development"][1:]]
    with pytest.raises(NQOpenError, match="share question text"):
        check_disjoint(leak, rows_twin)
    outside = dict(draw, audit=[draw["evaluation_candidates"][0], *draw["audit"][1:]])
    with pytest.raises(NQOpenError, match="audit rows must be development"):
        check_disjoint(outside, rows)


def test_pool_too_small_and_write_once(tmp_path):
    rows = _table(tmp_path, 50)
    with pytest.raises(NQOpenError, match="pool too small"):
        build_draw(rows, n_dev=40, n_audit=5, n_candidates=100)
    path = write_once({"a": 1}, tmp_path / "x" / "d.json")
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}
    with pytest.raises(NQOpenError, match="already exists"):
        write_once({"a": 2}, path)


def test_convert_parquet_writes_blocks_and_provenance(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from biprism.nqopen import convert_parquet

    def table(questions):
        return pa.table({"question": questions, "answer": [[f"ans {q}"] for q in questions]})

    train, val = tmp_path / "train.parquet", tmp_path / "val.parquet"
    pq.write_table(table([f"q{i}" for i in range(7)]), train)
    pq.write_table(table(["v0", "v1"]), val)
    out = tmp_path / "nq.tsv"
    info = convert_parquet(train, val, out, block_size=4)
    assert info == {"rows": 9, "blocks": 3}
    rows = load_rows("nqopen", out)
    assert [r["source"] for r in rows] == ["train"] * 7 + ["validation"] * 2
    assert rows[7]["source_index"] == "0" and json.loads(rows[8]["possible_answers"]) == ["ans v1"]
    assert {r["group"] for r in rows} <= {f"block-{b:03d}" for b in range(3)}
    with pytest.raises(NQOpenError, match="already exists"):
        convert_parquet(train, val, out)


def test_blocks_are_unrelated_to_the_draw(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from biprism.nqopen import convert_parquet

    n = 6000
    questions = [f"question number {i}" for i in range(n)]
    pq.write_table(pa.table({"question": questions, "answer": [["a"]] * n}), tmp_path / "t.parquet")
    pq.write_table(pa.table({"question": ["extra"], "answer": [["a"]]}), tmp_path / "v.parquet")
    out = tmp_path / "nq.tsv"
    convert_parquet(tmp_path / "t.parquet", tmp_path / "v.parquet", out, block_size=100)
    rows = load_rows("nqopen", out)
    draw = build_draw(rows, n_dev=600, n_audit=10, n_candidates=1200)
    by_id = {r["row_id"]: r["group"] for r in rows}
    assert len({by_id[i] for i in draw["development"]}) > 40  # 61 blocks; a seed clash gives 6
    assert len({by_id[i] for i in draw["evaluation_candidates"]}) > 55
