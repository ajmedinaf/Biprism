import pytest

from biprism.splits import SplitError, build_split, load_side, save_split


def _rows(n=200):
    return [{"id": str(i), "cat": f"c{i % 40}"} for i in range(n)]


def test_groups_never_cross():
    m = build_split(_rows(), "cat", "id")
    dev = {r["cat"] for r in _rows() if r["id"] in set(m["development"])}
    ev = {r["cat"] for r in _rows() if r["id"] in set(m["evaluation"])}
    assert not dev & ev
    assert len(m["development"]) + len(m["evaluation"]) == 200


def test_independent_of_row_order():
    a = build_split(_rows(), "cat", "id")
    b = build_split(list(reversed(_rows())), "cat", "id")
    assert a == b


def test_seed_changes_split():
    assert build_split(_rows(), "cat", "id", seed=1) != build_split(_rows(), "cat", "id", seed=2)


def test_duplicate_id_rejected():
    with pytest.raises(SplitError):
        build_split([{"id": "1", "cat": "a"}, {"id": "1", "cat": "b"}], "cat", "id")


def test_no_overwrite_and_lock(tmp_path):
    m = build_split(_rows(), "cat", "id")
    path = save_split(m, tmp_path / "s.json")
    with pytest.raises(SplitError):
        save_split(m, path)
    with pytest.raises(SplitError):
        load_side(path, "evaluation")
    assert load_side(path, "evaluation", freeze_tag="freeze-1") == m["evaluation"]
    assert load_side(path, "development") == m["development"]
