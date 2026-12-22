"""CPU tests for the PRE-MIS-005 draw on synthetic ids (no dataset, no lab folder)."""

import pytest

from biprism.mis5_draw import N_ITEMS, draw_ids
from biprism.mis5_stage2 import DRAW_SEED


def test_draw_is_seeded_sorted_and_disjoint_from_excluded() -> None:
    eligible = [f"nqopen-{i:05d}" for i in range(200)]
    excluded = set(eligible[:50])
    a = draw_ids(eligible, excluded, n=40)
    assert a == draw_ids(eligible, excluded, n=40)  # deterministic
    assert a == sorted(a)
    assert len(set(a)) == 40
    assert not set(a) & excluded


def test_draw_refuses_when_the_pool_is_too_small() -> None:
    eligible = [f"nqopen-{i:05d}" for i in range(10)]
    with pytest.raises(ValueError):
        draw_ids(eligible, set(eligible[:5]), n=6)


def test_constants_match_the_frozen_protocol() -> None:
    assert DRAW_SEED == 20261222
    assert N_ITEMS == 7500
