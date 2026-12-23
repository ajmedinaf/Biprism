"""TOML schema v2: a staged RAG study. Unknown keys and wrong types are refused, as in v1."""

from __future__ import annotations

import hashlib
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from biprism.runner.config import RunnerError, _check_section

SCHEMA_VERSION = 2
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_MODEL = {"id": str, "revision": str}
SECTIONS: dict[str, dict[str, type | tuple]] = {
    "study": {"id": str},
    "model": {**_MODEL, "layer": int, "site": str},
    "judge": _MODEL,
    "nli": _MODEL,
    "data": {"questions": list, "sha256": list},
    "rag": {
        "index_a": str,
        "index_a_sha256": str,
        "index_b": str,
        "index_b_sha256": str,
        "k1": float,
        "b": float,
        "top_k": int,
    },
    "generation": {
        "max_new_tokens": int,
        "batch_size": int,
        "samples_k": int,
        "temperature": float,
        "top_p": float,
        "sample_seed": int,
    },
    "decision": {
        "target_accuracy": float,
        "min_coverage_gain": float,
        "transfer_fraction": float,
        "brier_equivalence": float,
        "bootstrap_resamples": int,
        "bootstrap_seed": int,
        "fold_seed": int,
        "curve_seed": int,
        "control_seed": int,
        "curve_sizes": list,
        "curve_draws": int,
    },
    "limits": {"wall_clock_s": int},
    "causal": {"enabled": bool},
}


@dataclass(frozen=True)
class StudyConfig:
    raw: dict[str, Any]
    folder: Path
    config_sha256: str

    def __getitem__(self, section: str) -> dict[str, Any]:
        return self.raw[section]


def parse_study(text: str, folder: Path, digest: str) -> StudyConfig:
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise RunnerError(f"invalid TOML: {error}") from error
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise RunnerError(f"schema_version must be {SCHEMA_VERSION}")
    unknown = set(raw) - set(SECTIONS) - {"schema_version"}
    if unknown:
        raise RunnerError(f"unknown top-level keys: {sorted(unknown)}")
    for name, spec in SECTIONS.items():
        _check_section(name, raw.get(name), spec)
    hashes = [*raw["data"]["sha256"], raw["rag"]["index_a_sha256"], raw["rag"]["index_b_sha256"]]
    if not all(isinstance(h, str) and _HEX64.match(h) for h in hashes):
        raise RunnerError("every sha256 must be 64 lowercase hex characters")
    if len(raw["data"]["questions"]) != len(raw["data"]["sha256"]) or not raw["data"]["questions"]:
        raise RunnerError("[data] needs one sha256 per questions file")
    if not 0 < raw["decision"]["target_accuracy"] < 1:
        raise RunnerError("[decision].target_accuracy must be between 0 and 1")
    if raw["generation"]["samples_k"] < 2 or raw["generation"]["batch_size"] < 1:
        raise RunnerError("[generation] needs samples_k >= 2 and batch_size >= 1")
    if raw["model"]["site"] != "resid_post" or raw["model"]["layer"] < 0:
        raise RunnerError("[model] needs site 'resid_post' and a non-negative layer")
    if raw["causal"]["enabled"]:
        raise RunnerError("[causal].enabled must be false: no causal protocol exists")
    return StudyConfig(raw, folder, digest)


def load_study(path: str | Path) -> StudyConfig:
    path = Path(path)
    data = path.read_bytes()
    return parse_study(data.decode("utf-8"), path.parent, hashlib.sha256(data).hexdigest())
