"""Reconstruction substitution: replace a block's output with its SAE reconstruction.

The check asks how far the logits move when the residual stream at one site is
replaced by ``decode(encode(x))``. It is a fidelity measurement, not a causal claim.
"""

from __future__ import annotations

from typing import Any

from biprism.baseline import resolve_layer
from biprism.sae import JumpReluSae


def all_logits(model: Any, input_ids: Any, attention_mask: Any) -> Any:
    """Logits for every position, ``[seq, vocab]``, as float32 numpy."""
    import torch

    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    return out.logits[0].detach().float().cpu().numpy()


def _replace_hook(transform: Any, store: dict) -> Any:
    import numpy as np
    import torch

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        x = hidden.detach().float().cpu().numpy()
        recon = transform(x)
        store["x"] = x
        new = torch.from_numpy(np.asarray(recon)).to(device=hidden.device, dtype=hidden.dtype)
        return (new, *output[1:]) if is_tuple else new

    return hook


def sae_transform(sae: JumpReluSae) -> Any:
    """Replacement function: the SAE reconstruction of the activation."""
    return lambda x: sae.decode(sae.encode(x))


def control_transform(mode: str, sae: JumpReluSae | None = None, seed: int = 0) -> Any:
    """Controls: ``identity`` (must change nothing), ``zero``, ``mean`` over positions,
    and ``noise`` (Gaussian noise whose relative L2 equals the SAE error, per row)."""
    import numpy as np

    if mode == "identity":
        return lambda x: x
    if mode == "zero":
        return lambda x: np.zeros_like(x)
    if mode == "mean":
        return lambda x: np.broadcast_to(x.mean(axis=-2, keepdims=True), x.shape).copy()
    if mode == "noise":
        if sae is None:
            raise ValueError("noise control needs the SAE to match its error size")
        rng = np.random.default_rng(seed)

        def noisy(x: Any) -> Any:
            error = np.linalg.norm(x - sae.decode(sae.encode(x)), axis=-1, keepdims=True)
            noise = rng.standard_normal(x.shape).astype(np.float32)
            noise /= np.linalg.norm(noise, axis=-1, keepdims=True)
            return x + noise * error

        return noisy
    raise ValueError(f"unknown control mode: {mode}")


def substitute_logits(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    layer: int,
    sae: JumpReluSae | None = None,
    transform: Any = None,
) -> tuple[Any, dict]:
    """Run with the layer output replaced by ``transform(x)`` (default: SAE reconstruction)."""
    if transform is None:
        if sae is None:
            raise ValueError("give an SAE or a transform")
        transform = sae_transform(sae)
    module, _ = resolve_layer(model, layer)
    store: dict = {}
    handle = module.register_forward_hook(_replace_hook(transform, store))
    try:
        logits = all_logits(model, input_ids, attention_mask)
    finally:
        handle.remove()
    return logits, store


def logit_shift(plain: Any, substituted: Any) -> dict[str, float]:
    """Mean KL(plain || substituted) over positions, top-1 agreement, max |logit diff|."""
    import numpy as np

    def log_softmax(z: Any) -> Any:
        z = z.astype(np.float64)
        z = z - z.max(axis=-1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

    lp, lq = log_softmax(plain), log_softmax(substituted)
    kl = (np.exp(lp) * (lp - lq)).sum(axis=-1)
    return {
        "mean_kl": float(kl.mean()),
        "mean_kl_excluding_first": float(kl[1:].mean()) if len(kl) > 1 else float("nan"),
        "top1_agreement": float((plain.argmax(-1) == substituted.argmax(-1)).mean()),
        "max_abs_logit_diff": float(np.abs(plain - substituted).max()),
    }
