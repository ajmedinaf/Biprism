"""CPU checks for the PRE-MIS-006 driver helpers (no model, no GPU)."""

import pytest

from biprism.answers import PROMPT_TEMPLATE
from biprism.line1_baselines import SAMPLE_SEED
from biprism.mis6_driver import MAX_NEW_TOKENS, N_ITEMS, RUN_CAP_SECONDS, make_record, sample_seed


def test_sample_seed_follows_the_frozen_order() -> None:
    assert sample_seed(0) == SAMPLE_SEED == 20261225
    assert sample_seed(5) == SAMPLE_SEED + 5
    with pytest.raises(ValueError):
        sample_seed(-1)


def test_record_has_one_greedy_and_k_samples_with_frozen_settings() -> None:
    recs = make_record("nqopen-00001", 7, "Paris.", ["Paris", "paris", "Lyon", "Paris", "Nice"])
    assert [r["kind"] for r in recs] == ["greedy"] + ["sample"] * 5
    assert all(r["prompt_template"] == PROMPT_TEMPLATE for r in recs)
    assert all(r["max_new_tokens"] == MAX_NEW_TOKENS == 48 for r in recs)
    assert recs[1]["seed"] == sample_seed(7) and recs[1]["temperature"] == 0.7


def test_record_rejects_wrong_sample_count() -> None:
    with pytest.raises(ValueError):
        make_record("nqopen-00001", 0, "x", ["only", "two"])


def test_item_count_matches_the_draw() -> None:
    assert N_ITEMS == 5000 and RUN_CAP_SECONDS == 18000
