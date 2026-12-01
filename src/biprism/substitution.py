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


def _replace_hook(sae: JumpReluSae, store: dict) -> Any:
    import numpy as np
    import torch

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        x = hidden.detach().float().cpu().numpy()
        recon = sae.decode(sae.encode(x))
        store["x"] = x
        store["l0_mean"] = float((sae.encode(x) != 0).sum(axis=-1).mean())
        new = torch.from_numpy(np.asarray(recon)).to(device=hidden.device, dtype=hidden.dtype)
        return (new, *output[1:]) if is_tuple else new

    return hook


def substitute_logits(
    model: Any, input_ids: Any, attention_mask: Any, layer: int, sae: JumpReluSae
) -> tuple[Any, dict]:
    """Run with the layer output replaced by the SAE reconstruction."""
    module, _ = resolve_layer(model, layer)
    store: dict = {}
    handle = module.register_forward_hook(_replace_hook(sae, store))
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
        "top1_agreement": float((plain.argmax(-1) == substituted.argmax(-1)).mean()),
        "max_abs_logit_diff": float(np.abs(plain - substituted).max()),
    }
