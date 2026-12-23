"""Write-once run directory: a JSON manifest with the config hash and every rung record."""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from biprism.runner.config import RunnerConfig, RunnerError
from biprism.runner.report import render_markdown

MANIFEST = "manifest.json"
REPORT = "report.md"


def write_run(run_dir: str | Path, config: RunnerConfig, record: dict[str, Any]) -> Path:
    """Create ``run_dir`` and write the manifest and report. Refuses to overwrite a run."""
    folder = Path(run_dir)
    if folder.exists() and any(folder.iterdir()):
        raise RunnerError(f"run directory already contains files: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "study_id": config.study_id,
        "config_sha256": config.config_sha256,
        "model": {"id": config.model_id, "revision": config.model_revision},
        "layer": config.layer,
        "site": config.site,
        "data": {"path": config.data_path, "sha256": config.data_sha256},
        "written_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "ladder": record,
    }
    manifest_path = folder / MANIFEST
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (folder / REPORT).write_text(render_markdown(manifest), encoding="utf-8")
    return manifest_path
