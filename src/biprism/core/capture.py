"""Read-only activation capture and a verified on-disk artifact format.

``numpy`` is imported lazily so that ``import biprism`` stays light. The forward
hook never changes the computation: it returns ``None`` and stores a detached copy.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from biprism.core.provenance import ProvenanceError, sha256_file


class CaptureError(RuntimeError):
    """Raised when a capture is incomplete, misaligned or corrupt."""


def _numpy() -> Any:
    try:
        import numpy
    except ImportError as error:  # pragma: no cover - exercised only without numpy
        raise CaptureError("numpy is required for capture artifacts") from error
    return numpy


def _to_numpy(value: Any) -> Any:
    """Convert a tensor-like object to a float32 numpy array (detached copy)."""
    np = _numpy()
    if hasattr(value, "detach"):
        value = value.detach().cpu().float().numpy()
    return np.array(value, dtype=np.float32, copy=True)


class ActivationRecorder:
    """Stores one read-only copy of a module output per forward pass."""

    def __init__(self) -> None:
        self.captures: list[Any] = []
        self._handle: Any = None

    def _hook(self, _module: Any, _inputs: Any, output: Any) -> None:
        tensor = output[0] if isinstance(output, tuple) else output
        self.captures.append(_to_numpy(tensor))
        return None  # never modify the module output

    def attach(self, module: Any) -> None:
        if self._handle is not None:
            raise CaptureError("recorder is already attached")
        self._handle = module.register_forward_hook(self._hook)

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def single(self) -> Any:
        """Return the capture; require exactly one per pass."""
        if len(self.captures) != 1:
            raise CaptureError(f"expected exactly one capture, got {len(self.captures)}")
        return self.captures[0]


@dataclass(frozen=True)
class CaptureMeta:
    """Identity of one captured prompt."""

    prompt_id: str
    layer: int
    site: str
    source_dtype: str
    hidden_size: int


def validate_capture(
    activation: Any, token_ids: list[int], attention_mask: list[int], hidden_size: int
) -> None:
    """Check shape ``[1, seq, hidden]``, token alignment, mask and finiteness."""
    np = _numpy()
    shape = tuple(activation.shape)
    if len(shape) != 3 or shape[0] != 1 or shape[2] != hidden_size:
        raise CaptureError(f"unexpected activation shape {shape}; expected (1, seq, {hidden_size})")
    if shape[1] != len(token_ids):
        raise CaptureError(f"sequence length {shape[1]} does not match {len(token_ids)} tokens")
    if len(attention_mask) != len(token_ids) or any(m != 1 for m in attention_mask):
        raise CaptureError("attention mask must be all ones with the same length as the tokens")
    if not np.isfinite(activation).all():
        raise CaptureError("activation contains non-finite values")


def save_capture(
    directory: str | Path,
    meta: CaptureMeta,
    token_ids: list[int],
    attention_mask: list[int],
    activation: Any,
) -> Path:
    """Write ``<prompt_id>.npz`` and a JSON sidecar with checksum. No overwriting."""
    np = _numpy()
    validate_capture(activation, token_ids, attention_mask, meta.hidden_size)
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    data_path = folder / f"{meta.prompt_id}.npz"
    sidecar = folder / f"{meta.prompt_id}.json"
    if data_path.exists() or sidecar.exists():
        raise ProvenanceError(f"capture already exists for prompt {meta.prompt_id}")
    np.savez(
        data_path,
        activation=activation.astype(np.float32),
        token_ids=np.asarray(token_ids, dtype=np.int64),
        attention_mask=np.asarray(attention_mask, dtype=np.int8),
    )
    record = {**asdict(meta), "sha256": sha256_file(data_path), "n_tokens": len(token_ids)}
    sidecar.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return data_path


def load_capture(directory: str | Path, prompt_id: str) -> tuple[CaptureMeta, dict[str, Any]]:
    """Load and re-verify a capture without invoking a model."""
    np = _numpy()
    folder = Path(directory)
    data_path = folder / f"{prompt_id}.npz"
    sidecar = folder / f"{prompt_id}.json"
    if not data_path.exists() or not sidecar.exists():
        raise CaptureError(f"capture files not found for prompt {prompt_id}")
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    if sha256_file(data_path) != record["sha256"]:
        raise CaptureError(f"checksum mismatch for prompt {prompt_id}")
    with np.load(data_path) as archive:
        arrays = {name: archive[name] for name in archive.files}
    meta = CaptureMeta(
        prompt_id=record["prompt_id"],
        layer=record["layer"],
        site=record["site"],
        source_dtype=record["source_dtype"],
        hidden_size=record["hidden_size"],
    )
    validate_capture(
        arrays["activation"],
        arrays["token_ids"].tolist(),
        arrays["attention_mask"].tolist(),
        meta.hidden_size,
    )
    return meta, arrays


# ---------------------------------------------------------------------------
# Batching helpers (pure numpy). With one row they reduce to the single-prompt path.
# ---------------------------------------------------------------------------


def pad_batch(
    token_id_rows: list[list[int]], pad_id: int, padding_side: str = "right"
) -> tuple[list[list[int]], list[list[int]]]:
    """Pad token rows to a common length and return ``(input_ids, attention_mask)``."""
    if padding_side not in ("left", "right"):
        raise CaptureError(f"padding_side must be 'left' or 'right', got {padding_side!r}")
    if not token_id_rows or any(len(row) == 0 for row in token_id_rows):
        raise CaptureError("every row needs at least one token")
    width = max(len(row) for row in token_id_rows)
    ids: list[list[int]] = []
    mask: list[list[int]] = []
    for row in token_id_rows:
        fill = width - len(row)
        if padding_side == "right":
            ids.append(list(row) + [pad_id] * fill)
            mask.append([1] * len(row) + [0] * fill)
        else:
            ids.append([pad_id] * fill + list(row))
            mask.append([0] * fill + [1] * len(row))
    return ids, mask


def readout_positions(attention_mask: list[list[int]]) -> list[int]:
    """Index of the last real (mask 1) token in each row, for left or right padding."""
    positions: list[int] = []
    for row in attention_mask:
        real = [i for i, m in enumerate(row) if m == 1]
        if not real:
            raise CaptureError("a row has no real tokens")
        positions.append(real[-1])
    return positions


def unpad_rows(activation: Any, attention_mask: list[list[int]]) -> list[Any]:
    """Split a ``[batch, seq, hidden]`` activation into per-row ``[n_real, hidden]`` arrays."""
    np = _numpy()
    array = np.asarray(activation)
    if array.ndim != 3 or array.shape[0] != len(attention_mask):
        raise CaptureError(
            f"activation shape {array.shape} does not match {len(attention_mask)} rows"
        )
    rows: list[Any] = []
    for i, row in enumerate(attention_mask):
        if len(row) != array.shape[1]:
            raise CaptureError("attention mask width does not match the sequence length")
        keep = np.asarray(row, dtype=bool)
        rows.append(array[i][keep].copy())
    return rows
