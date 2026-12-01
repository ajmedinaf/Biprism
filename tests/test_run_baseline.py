import json

import pytest

pytest.importorskip("numpy")

from biprism.run_baseline import main  # noqa: E402


def test_compare_needs_two_runs(tmp_path):
    with pytest.raises(SystemExit):
        main(["compare", "--a", str(tmp_path)])


def test_fixture_file_is_valid_and_has_unique_ids():
    from pathlib import Path

    data = json.loads(Path("fixtures/baseline_prompts.json").read_text(encoding="utf-8"))
    ids = [p["id"] for p in data["prompts"]]
    assert len(ids) == len(set(ids)) == 12
    assert {p["band"] for p in data["prompts"]} == {"short", "medium", "long"}
