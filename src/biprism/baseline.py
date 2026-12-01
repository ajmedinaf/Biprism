"""Measurement baseline: paired plain and hooked forward passes, and run comparison.

Heavy libraries (``torch``) are imported inside functions. The core functions take an
already loaded model, so they can be tested with a tiny random model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from biprism.capture import (
    ActivationRecorder,
    CaptureError,
    CaptureMeta,
    _numpy,
    load_capture,
    save_capture,
)

LAYER_PATHS = (
    "model.language_model.layers",
    "language_model.model.layers",
    "model.layers",
)


def resolve_layer(model: Any, layer: int) -> tuple[Any, str]:
    """Find the decoder block ``layer`` and return it with its resolved path."""
    for base in LAYER_PATHS:
        node: Any = model
        try:
            for part in base.split("."):
                node = getattr(node, part)
            module = node[layer]
        except (AttributeError, IndexError):
            continue
        return module, f"{base}[{layer}]"
    raise CaptureError(f"could not resolve layer {layer}; tried {LAYER_PATHS}")


def last_token_logits(model: Any, input_ids: Any, attention_mask: Any) -> Any:
    """Run one forward pass and return the final-token logits as float32 numpy."""
    import torch

    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    return out.logits[0, -1].detach().float().cpu().numpy()


@dataclass(frozen=True)
class PairResult:
    """Outcome of the plain/hooked comparison for one prompt."""

    prompt_id: str
    n_tokens: int
    exact_equal: bool
    max_abs_logit_diff: float
    argmax_agree: bool


def run_pair(
    model: Any, prompt_id: str, input_ids: Any, attention_mask: Any, layer: int
) -> tuple[PairResult, Any]:
    """Plain pass, then hooked pass on the same input; return result and activation."""
    np = _numpy()
    plain = last_token_logits(model, input_ids, attention_mask)
    module, _ = resolve_layer(model, layer)
    recorder = ActivationRecorder()
    recorder.attach(module)
    try:
        hooked = last_token_logits(model, input_ids, attention_mask)
    finally:
        recorder.remove()
    activation = recorder.single()
    result = PairResult(
        prompt_id=prompt_id,
        n_tokens=int(input_ids.shape[1]),
        exact_equal=bool(np.array_equal(plain, hooked)),
        max_abs_logit_diff=float(np.max(np.abs(plain - hooked))),
        argmax_agree=bool(plain.argmax() == hooked.argmax()),
    )
    return result, activation


def compare_runs(dir_a: str | Path, dir_b: str | Path, prompt_ids: list[str]) -> list[dict]:
    """Compare captures of two runs: token identity and FP32 activation differences."""
    np = _numpy()
    rows = []
    for prompt_id in prompt_ids:
        _, a = load_capture(dir_a, prompt_id)
        _, b = load_capture(dir_b, prompt_id)
        same_tokens = bool(
            np.array_equal(a["token_ids"], b["token_ids"])
            and np.array_equal(a["attention_mask"], b["attention_mask"])
        )
        diff = np.abs(a["activation"].astype(np.float32) - b["activation"].astype(np.float32))
        norm = float(np.linalg.norm(a["activation"].astype(np.float32)))
        delta = float(np.linalg.norm(a["activation"] - b["activation"]))
        rows.append(
            {
                "prompt_id": prompt_id,
                "same_tokens": same_tokens,
                "max_abs_diff": float(diff.max()),
                "relative_l2": None if norm == 0.0 else delta / norm,
                "zero_norm": norm == 0.0,
            }
        )
    return rows


def run_fixture(
    model: Any, encode: Any, prompts: list[dict], layer: int, out_dir: str | Path
) -> list[PairResult]:
    """Capture every prompt once; ``encode(text)`` returns ids, mask tensors and the text."""
    results = []
    hidden = int(model.config.get_text_config().hidden_size)
    for item in prompts:
        input_ids, attention_mask, serialized = encode(item["text"])
        result, activation = run_pair(model, item["id"], input_ids, attention_mask, layer)
        meta = CaptureMeta(
            prompt_id=item["id"],
            layer=layer,
            site="resid_post",
            source_dtype=str(next(model.parameters()).dtype).replace("torch.", ""),
            hidden_size=hidden,
        )
        save_capture(
            out_dir,
            meta,
            input_ids[0].tolist(),
            attention_mask[0].tolist(),
            activation,
        )
        (Path(out_dir) / f"{item['id']}.prompt.txt").write_text(serialized, encoding="utf-8")
        results.append(result)
    (Path(out_dir) / "pair_results.json").write_text(
        json.dumps([r.__dict__ for r in results], indent=2) + "\n", encoding="utf-8"
    )
    return results
