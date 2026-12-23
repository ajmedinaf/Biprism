"""Write-once files for the staged runner: JSONL rows, arrays and a hash manifest per stage."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from biprism.runner.config import RunnerError


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: str | Path, expected_sha256: str | None = None) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise RunnerError(f"missing file: {path}")
    if expected_sha256 is not None and sha256(path) != expected_sha256:
        raise RunnerError(f"SHA-256 of {path.name} does not match the configuration")
    # Split on "\n" only: str.splitlines also breaks on characters such as U+2028 inside a string.
    lines = path.read_text(encoding="utf-8").split("\n")
    return [json.loads(line) for line in lines if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    """Create ``path``; refuse to replace it."""
    try:
        with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    except FileExistsError as error:
        raise RunnerError(f"{path} already exists; outputs are write-once") from error


class Stage:
    """One output directory. It is created once and closed with a manifest of file hashes."""

    def __init__(self, folder: str | Path, name: str, inputs: dict[str, str]) -> None:
        self.folder, self.name, self.inputs = Path(folder), name, inputs
        try:
            self.folder.mkdir(parents=True)
        except FileExistsError as error:
            raise RunnerError(f"stage output already exists: {self.folder}") from error
        self.started = datetime.now(UTC)

    def path(self, name: str) -> Path:
        return self.folder / name

    def close(self, status: str = "completed", **extra: Any) -> Path:
        ended = datetime.now(UTC)
        files = sorted(p for p in self.folder.iterdir() if p.is_file())
        record = {
            "stage": self.name,
            "status": status,
            "started_utc": self.started.isoformat(timespec="seconds"),
            "elapsed_s": round((ended - self.started).total_seconds(), 1),
            "python": platform.python_version(),
            "inputs": self.inputs,
            "outputs": {p.name: sha256(p) for p in files},
            **extra,
        }
        target = self.folder / "stage.json"
        with target.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        return target


def check_stage(folder: str | Path) -> dict[str, Any]:
    """Read a finished stage and verify every output hash."""
    folder = Path(folder)
    manifest = folder / "stage.json"
    if not manifest.is_file():
        raise RunnerError(f"stage did not finish: {folder}")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if record["status"] != "completed":
        raise RunnerError(f"stage {folder.name} has status {record['status']!r}")
    for name, digest in record["outputs"].items():
        if sha256(folder / name) != digest:
            raise RunnerError(f"{folder.name}/{name} changed after the stage closed")
    return record
