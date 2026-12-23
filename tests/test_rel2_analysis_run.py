import hashlib
import json
from pathlib import Path

import pytest

from biprism import rel1_run
from biprism.rel2_analysis_run import load_records


def shard(folder, records):
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()
    (folder / "answers.jsonl").write_bytes(body)
    (folder / "states.npy").write_bytes(b"states")
    summary = {
        "answers_sha256": hashlib.sha256(body).hexdigest(),
        "states_sha256": hashlib.sha256(b"states").hexdigest(),
    }
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_reads_a_line_separator_inside_an_answer(tmp_path):
    records = [{"answer": "one\u0085two"}, {"answer": "three"}]
    shard(tmp_path, records)
    with pytest.raises(json.JSONDecodeError):  # the frozen reader
        rel1_run.load_records(tmp_path)
    assert load_records(tmp_path) == records


@pytest.mark.parametrize("name", ["answers.jsonl", "states.npy"])
def test_rejects_a_changed_shard(tmp_path, name):
    shard(tmp_path, [{"answer": "one"}])
    (tmp_path / name).write_bytes(b"{}\n")
    with pytest.raises(SystemExit, match="changed"):
        load_records(tmp_path)


def test_stored_predictions_give_the_reported_gain():
    """The published rows are enough to recompute the primary result."""
    validation = Path(__file__).resolve().parents[1] / "docs" / "validation"
    text = (validation / "pre-rel-002-predictions.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines()]
    assert set(rows[0]) == {"row_id", "group", "part", "incorrect", "p_incorrect"}  # no text
    test = [r for r in rows if r["part"] == "test"]
    loss = {
        name: sum((r["p_incorrect"][name] - r["incorrect"]) ** 2 for r in test) / len(test)
        for name in ("B", "B+S")
    }
    result = json.loads((validation / "pre-rel-002-analysis.json").read_text(encoding="utf-8"))
    stored = result["contrasts"]["primary"]["brier_gain"]["estimate"]
    assert loss["B"] - loss["B+S"] == pytest.approx(stored, abs=1e-6)
    extra = json.loads((validation / "pre-rel-002-exploratory.json").read_text(encoding="utf-8"))
    assert extra["baselines"]["output_sampling_ptrue"]["gain"] == pytest.approx(stored, abs=1e-9)
