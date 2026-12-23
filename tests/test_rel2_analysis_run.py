import hashlib
import json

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
