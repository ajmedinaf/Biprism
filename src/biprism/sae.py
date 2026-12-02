"""JumpReLU sparse autoencoder in float32 (numpy), for reconstruction checks.

    pre   = x @ w_enc + b_enc
    z     = where(pre > threshold, pre, 0)
    recon = z @ w_dec + b_dec

Only arithmetic is checked here. Reconstruction does not show that features are
semantically meaningful or that the SAE preserves the behavior of the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED = ("w_enc", "w_dec", "b_enc", "b_dec", "threshold")


class SaeError(ValueError):
    """Raised when SAE weights are missing, mis-shaped or cannot be loaded."""


def _numpy() -> Any:
    import numpy

    return numpy


@dataclass(frozen=True)
class JumpReluSae:
    w_enc: Any
    w_dec: Any
    b_enc: Any
    b_dec: Any
    threshold: Any

    @property
    def d_model(self) -> int:
        return int(self.w_enc.shape[0])

    @property
    def d_sae(self) -> int:
        return int(self.w_enc.shape[1])

    def encode(self, x: Any) -> Any:
        np = _numpy()
        x = np.asarray(x, dtype=np.float32)
        if x.shape[-1] != self.d_model:
            raise SaeError(f"input width {x.shape[-1]} does not match d_model {self.d_model}")
        pre = x @ self.w_enc + self.b_enc
        return np.where(pre > self.threshold, pre, np.float32(0.0)).astype(np.float32)

    def decode(self, z: Any) -> Any:
        return (z @ self.w_dec + self.b_dec).astype(_numpy().float32)


def from_arrays(arrays: dict[str, Any]) -> JumpReluSae:
    """Build an SAE from named arrays and validate shapes (everything cast to float32)."""
    np = _numpy()
    missing = [name for name in REQUIRED if name not in arrays]
    if missing:
        raise SaeError(f"missing arrays: {', '.join(missing)}")
    values = {name: np.asarray(arrays[name], dtype=np.float32) for name in REQUIRED}
    d_model, d_sae = values["w_enc"].shape
    expected = {
        "w_dec": (d_sae, d_model),
        "b_enc": (d_sae,),
        "b_dec": (d_model,),
        "threshold": (d_sae,),
    }
    for name, shape in expected.items():
        if values[name].shape != shape:
            raise SaeError(f"{name} has shape {values[name].shape}, expected {shape}")
    return JumpReluSae(**values)


def load(path: str | Path) -> JumpReluSae:
    """Load from a ``.safetensors`` or ``.npz`` file holding the five named arrays."""
    path = Path(path)
    if not path.exists():
        raise SaeError(f"SAE file not found: {path}")
    if path.suffix == ".npz":
        with _numpy().load(path) as archive:
            return from_arrays({name: archive[name] for name in archive.files})
    if path.suffix == ".safetensors":
        try:
            from safetensors.numpy import load_file
        except ImportError as error:
            raise SaeError("safetensors is required to read this file") from error
        return from_arrays(load_file(str(path)))
    raise SaeError(f"unsupported SAE file type: {path.suffix}")


def reconstruction_metrics(sae: JumpReluSae, x: Any) -> dict[str, float]:
    """Mean L0, relative L2 error and fraction of variance unexplained on rows of ``x``."""
    np = _numpy()
    x = np.asarray(x, dtype=np.float32).reshape(-1, sae.d_model)
    z = sae.encode(x)
    recon = sae.decode(z)
    residual = x - recon
    total = float(((x - x.mean(axis=0)) ** 2).sum())
    return {
        "l0_mean": float((z != 0).sum(axis=1).mean()),
        "relative_l2": float(np.linalg.norm(residual) / np.linalg.norm(x)),
        "fvu": float((residual**2).sum() / total) if total > 0 else float("nan"),
    }
