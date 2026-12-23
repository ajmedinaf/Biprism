"""Run the frozen PRE-REL-002 analysis with a corrected file reader.

    python -m biprism.rel2_analysis_run --lab-root . --out docs/validation

The frozen reader (``biprism.rel1_run.load_records``) splits the answer file with ``str.splitlines``,
which also breaks at characters such as U+0085. One sampled answer of the main run holds that
character inside a JSON string, so the frozen command stopped with a decoding error before it
computed anything. This module splits at line feeds only and checks each shard against the hashes
written when it was generated. The analysis itself is the frozen one, unchanged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from biprism import rel2_analysis


def load_records(folder: Path) -> list[dict]:
    body = (folder / "answers.jsonl").read_bytes()
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    states = hashlib.sha256((folder / "states.npy").read_bytes()).hexdigest()
    if hashlib.sha256(body).hexdigest() != summary["answers_sha256"]:
        raise SystemExit(f"{folder.name}: the answers changed after the run")
    if states != summary["states_sha256"]:
        raise SystemExit(f"{folder.name}: the states changed after the run")
    return [json.loads(line) for line in body.decode("utf-8").split("\n") if line]


def main(argv: list[str] | None = None) -> int:
    rel2_analysis.load_records = load_records
    return rel2_analysis.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
