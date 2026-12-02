"""Run provenance: identifiers, checksums, environment facts and manifests.

Standard library only. A run directory is created once and never overwritten.
"""

from __future__ import annotations

import hashlib
import json
import platform
import secrets
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

MANIFEST_NAME = "manifest.json"


class ProvenanceError(RuntimeError):
    """Raised when provenance information is missing or would be overwritten."""


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def new_run_id(prefix: str, now: datetime | None = None) -> str:
    """Return a sortable run ID such as ``cap-20261207T101500Z-1a2b3c4d``."""
    if not prefix or not prefix.replace("-", "").isalnum():
        raise ValueError("prefix must be non-empty and alphanumeric (hyphens allowed)")
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    return f"{prefix}-{moment:%Y%m%dT%H%M%SZ}-{secrets.token_hex(4)}"


def git_state(repo: str | Path) -> dict[str, object]:
    """Return the commit and dirty flag of ``repo``, or explicit unknowns."""

    def run(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(repo), *args],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return result.stdout.strip()

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {
        "commit": commit,
        "dirty": None if status is None else bool(status),
    }


def package_versions(names: list[str]) -> dict[str, str | None]:
    """Return installed versions for ``names``; ``None`` when not installed."""
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def environment_info(packages: list[str] | None = None) -> dict[str, object]:
    """Return facts about the interpreter and operating system."""
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": package_versions(packages or []),
    }


@dataclass
class RunManifest:
    """Record written next to the artifacts of one run."""

    run_id: str
    kind: str
    created_utc: str
    status: str = "started"
    protocol: str | None = None
    config_hash: str | None = None
    git: dict[str, object] = field(default_factory=dict)
    environment: dict[str, object] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def create_run_dir(root: str | Path, run_id: str) -> Path:
    """Create ``root/run_id``; fail if it already exists (no overwriting)."""
    path = Path(root) / run_id
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ProvenanceError(f"run directory already exists: {path}") from error
    return path


def write_manifest(run_dir: str | Path, manifest: RunManifest) -> Path:
    """Write ``manifest.json`` once. A second write needs a new run."""
    target = Path(run_dir) / MANIFEST_NAME
    if target.exists():
        raise ProvenanceError(f"manifest already exists: {target}")
    target.write_text(
        json.dumps(asdict(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def read_manifest(run_dir: str | Path) -> dict[str, object]:
    """Read a manifest back as a dictionary."""
    target = Path(run_dir) / MANIFEST_NAME
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ProvenanceError(f"manifest not found: {target}") from error
