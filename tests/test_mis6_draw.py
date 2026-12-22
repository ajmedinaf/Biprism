"""CPU checks for the PRE-MIS-006 draw constants and disjointness helper."""

from biprism.mis5_draw import draw_ids
from biprism.mis6_draw import DRAW_SEED, N_ITEMS


def test_constants_match_owner_decision() -> None:
    assert N_ITEMS == 5000
    assert DRAW_SEED == 20261226


def test_stage2_ids_are_excluded_from_the_sample() -> None:
    eligible = [f"nqopen-{i:05d}" for i in range(400)]
    stage2 = set(eligible[:100])
    out = draw_ids(eligible, stage2, n=200, seed=DRAW_SEED)
    assert not set(out) & stage2
    assert len(out) == 200
