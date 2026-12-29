import numpy as np
import pytest

from biprism import sk_data as data
from biprism.sk_scan import scan_folder, summarize
from biprism.sk_stats import dispersion, required_items


def test_gsm8k_rule_reads_the_last_number_after_the_marker():
    assert data.final_number("so 3 + 4\n#### 1,007.") == 1007
    assert data.final_number("The total is $7.50") == 7.5
    assert data.is_correct("gsm8k", "#### 72", ["72"])
    assert not data.is_correct("gsm8k", "#### 72", ["72"], truncated=True)
    assert not data.is_correct("gsm8k", "no number", ["72"])


def test_alias_rule_needs_a_whole_word():
    assert data.is_correct("nqopen", "It was in Paris, France.", ["paris"])
    assert not data.is_correct("nqopen", "Parisian life", ["paris"])


def test_forced_answers_are_half_correct_and_the_rest_never_match():
    rows = [{"row_id": f"r{i}", "aliases": [f"key{i}"]} for i in range(20)]
    out = data.forced_answers("nqopen", rows, 1)
    assert sum(f["correct"] for f in out) == 10
    for row, forced in zip(rows, out, strict=True):
        assert data.is_correct("nqopen", forced["text"], row["aliases"]) == forced["correct"]
    assert out == data.forced_answers("nqopen", rows, 1)


def test_uncleared_licence_blocks_the_dataset(tmp_path, monkeypatch):
    assert data.licence_entry("gsm8k")["licence"] == "MIT"
    assert "owner decision" in data.licence_entry("triviaqa")["cleared_by"]
    record = tmp_path / "licences.json"
    record.write_text('{"datasets": {"x": {"cleared": false}}}', encoding="utf-8")
    monkeypatch.setattr(data, "LICENCES", record)
    with pytest.raises(data.DataError):
        data.licence_entry("x")


def test_sample_size_rule_of_amendment_1():
    assert required_items(0.15) == 1800
    assert required_items(0.18) == 2544
    assert required_items(1.0) == 4000


def test_dispersion_returns_no_effect_estimate():
    rng = np.random.default_rng(0)
    items = np.repeat([f"i{i}" for i in range(60)], 4)
    y = rng.integers(0, 2, 240)
    out = dispersion(rng.normal(size=(240, 3)), rng.random(240), rng.random(240) + y, y, items)
    assert set(out) == {"sigma", "items", "required_items"}
    assert out["items"] == 60 and out["sigma"] > 0


def test_scan_counts_ids_and_skips_a_full_table(tmp_path):
    (tmp_path / "a.json").write_text('["nqopen-00001", "nqopen-00002"]')
    (tmp_path / "full.tsv").write_text(" ".join(f"nqopen-{i:05d}" for i in range(60_001)))
    ids, files, skipped = scan_folder(tmp_path)
    assert ids == {"nqopen-00001", "nqopen-00002"} and files == 2 and len(skipped) == 1
    rows = [{"row_id": f"nqopen-{i:05d}", "question": f"q{i}"} for i in range(5)]
    assert summarize(rows, ids)["eligible_unused"] == 3


def test_neutral_control_is_costed_on_500_gsm8k_rows():
    from biprism.sk_stage0 import cost_hours

    seconds = {"nqopen": {"greedy": 0.0}, "gsm8k": {"neutral": 36.0}}
    assert cost_hours(seconds, 0.0, 0.5, 1800)["sq123_hours"] == pytest.approx(5.0)
