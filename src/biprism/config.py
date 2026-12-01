"""Typed run configuration loaded from TOML, with explicit validation errors."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

ALLOWED_DTYPES = ("bfloat16", "float16", "float32")
ALLOWED_SITES = ("resid_post",)


class ConfigError(ValueError):
    """Raised when a configuration is missing a field or has an invalid value."""


@dataclass(frozen=True)
class CaptureConfig:
    """Settings of one activation-capture run."""

    seed: int
    model_path: str
    layer: int
    site: str = "resid_post"
    dtype: str = "bfloat16"
    device: str = "cuda"
    attn_implementation: str = "eager"
    fixture_path: str = ""

    def __post_init__(self) -> None:
        if self.layer < 0:
            raise ConfigError("layer must be >= 0")
        if self.site not in ALLOWED_SITES:
            raise ConfigError(f"site must be one of {ALLOWED_SITES}, got {self.site!r}")
        if self.dtype not in ALLOWED_DTYPES:
            raise ConfigError(f"dtype must be one of {ALLOWED_DTYPES}, got {self.dtype!r}")
        if not self.model_path:
            raise ConfigError("model_path is required")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def hash(self) -> str:
        """Stable hash of the configuration, for run manifests."""
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def load_capture_config(path: str | Path) -> CaptureConfig:
    """Load a ``[capture]`` table from a TOML file."""
    try:
        with Path(path).open("rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError as error:
        raise ConfigError(f"config not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"invalid TOML in {path}: {error}") from error
    table = data.get("capture")
    if not isinstance(table, dict):
        raise ConfigError("missing [capture] table")
    required = {"seed", "model_path", "layer"}
    missing = sorted(required - table.keys())
    if missing:
        raise ConfigError(f"missing required fields: {', '.join(missing)}")
    unknown = sorted(set(table) - set(CaptureConfig.__dataclass_fields__))
    if unknown:
        raise ConfigError(f"unknown fields: {', '.join(unknown)}")
    return CaptureConfig(**table)
