"""Study rows for the runner: a TSV with columns ``id``, ``prompt``, ``label`` (0/1), ``group``.

The file's SHA-256 must equal ``[data].sha256`` in the configuration before any row is read.
"""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

from biprism.runner.config import RunnerConfig, RunnerError

REQUIRED = ("id", "prompt", "label", "group")


@dataclass(frozen=True)
class Row:
    row_id: str
    prompt: str
    label: int
    group: str


def load_rows(path: str | Path, config: RunnerConfig) -> list[Row]:
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != config.data_sha256:
        raise RunnerError(f"data SHA-256 {digest} does not match the configuration")
    text = data.decode("utf-8")
    # newline="" lets the csv module keep line breaks inside quoted prompts.
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter="\t")
    if reader.fieldnames is None or any(c not in reader.fieldnames for c in REQUIRED):
        raise RunnerError(f"data must have columns {list(REQUIRED)}")
    rows: list[Row] = []
    seen: set[str] = set()
    for line in reader:
        if line["id"] in seen:
            raise RunnerError(f"duplicate id {line['id']!r}")
        seen.add(line["id"])
        if line["label"] not in ("0", "1"):
            raise RunnerError(f"label must be 0 or 1, got {line['label']!r} for {line['id']!r}")
        rows.append(Row(line["id"], line["prompt"], int(line["label"]), line["group"]))
    if len({r.label for r in rows}) < 2:
        raise RunnerError("the data needs both labels")
    return rows
