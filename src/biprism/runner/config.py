"""TOML schema v1 for the runner. Unknown keys and wrong types are refused.

The schema version lives in code and is tested in CI. Each concrete study file is frozen by
SHA-256 in its manifest before its first real run; the schema itself has no preregistration.
"""

from __future__ import annotations

import hashlib
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class RunnerError(RuntimeError):
    """Raised when a configuration or a run is invalid."""


@dataclass(frozen=True)
class RunnerConfig:
    study_id: str
    model_id: str
    model_revision: str
    layer: int
    site: str
    data_path: str
    data_sha256: str
    baseline_k: int
    min_gain: float
    max_control_gain: float
    causal_alphas: tuple[float, float]
    config_sha256: str
    causal_enabled: bool = True


_SECTIONS: dict[str, dict[str, type | tuple]] = {
    "study": {"id": str},
    "model": {"id": str, "revision": str, "layer": int, "site": str},
    "data": {"path": str, "sha256": str},
    "baselines": {"k": int},
    "thresholds": {"min_gain": float, "max_control_gain": float, "causal_alphas": list},
}


def _check_section(name: str, table: Any, spec: dict[str, type | tuple]) -> None:
    if not isinstance(table, dict):
        raise RunnerError(f"[{name}] must be a table")
    unknown = set(table) - set(spec)
    if unknown:
        raise RunnerError(f"[{name}] has unknown keys: {sorted(unknown)}")
    for key, kind in spec.items():
        if key not in table:
            raise RunnerError(f"[{name}] is missing key {key!r}")
        value = table[key]
        if kind is float:
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif kind is int:
            ok = isinstance(value, int) and not isinstance(value, bool)
        else:
            ok = isinstance(value, kind)
        if not ok:
            raise RunnerError(f"[{name}].{key} must be {kind.__name__}")


def parse_config(text: str, config_sha256: str) -> RunnerConfig:
    """Validate TOML text against schema v1."""
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise RunnerError(f"invalid TOML: {error}") from error
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise RunnerError(f"schema_version must be {SCHEMA_VERSION}")
    allowed = set(_SECTIONS) | {"schema_version", "causal"}
    if set(raw) - allowed:
        raise RunnerError(f"unknown top-level keys: {sorted(set(raw) - allowed)}")
    for name, spec in _SECTIONS.items():
        _check_section(name, raw.get(name), spec)
    if "causal" in raw:  # optional: a study without a causal protocol switches the rung off
        _check_section("causal", raw["causal"], {"enabled": bool})

    data_sha = raw["data"]["sha256"]
    if not _HEX64.match(data_sha):
        raise RunnerError("[data].sha256 must be 64 lowercase hex characters")
    if raw["baselines"]["k"] < 2:
        raise RunnerError("[baselines].k must be at least 2")
    if raw["model"]["layer"] < 0:
        raise RunnerError("[model].layer must be non-negative")
    if raw["model"]["site"] not in ("resid_post", "resid_pre"):
        raise RunnerError("[model].site must be 'resid_post' or 'resid_pre'")
    thr = raw["thresholds"]
    if thr["min_gain"] <= 0 or thr["max_control_gain"] < 0:
        raise RunnerError("[thresholds] gains must be positive (min) and non-negative (control)")
    alphas = thr["causal_alphas"]
    if len(alphas) != 2 or not all(isinstance(a, (int, float)) for a in alphas):
        raise RunnerError("[thresholds].causal_alphas must be two numbers")
    if alphas[0] >= 0 or alphas[1] <= 0:
        raise RunnerError("[thresholds].causal_alphas must be a negative and a positive value")

    return RunnerConfig(
        study_id=raw["study"]["id"],
        model_id=raw["model"]["id"],
        model_revision=raw["model"]["revision"],
        layer=raw["model"]["layer"],
        site=raw["model"]["site"],
        data_path=raw["data"]["path"],
        data_sha256=data_sha,
        baseline_k=raw["baselines"]["k"],
        min_gain=float(thr["min_gain"]),
        max_control_gain=float(thr["max_control_gain"]),
        causal_alphas=(float(alphas[0]), float(alphas[1])),
        config_sha256=config_sha256,
        causal_enabled=raw.get("causal", {}).get("enabled", True),
    )


def load_config(path: str | Path) -> RunnerConfig:
    """Read a TOML file, hash its bytes, and validate it."""
    data = Path(path).read_bytes()
    return parse_config(data.decode("utf-8"), hashlib.sha256(data).hexdigest())
