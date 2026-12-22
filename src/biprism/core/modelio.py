"""Model loading and layer lookup for the models of PRE-GEN-001 (heavy imports inside).

The reference model keeps the loader of the closed studies (``Gemma3ForConditionalGeneration``);
the other models use ``AutoModelForCausalLM``. The residual site is always the output of a
decoder block, found by ``baseline.resolve_layer`` (it tries the known paths).
"""

from __future__ import annotations

from typing import Any

from biprism.baseline import LAYER_PATHS
from biprism.core.capture import CaptureError

REFERENCE_HF_ID = "google/gemma-3-4b-it"


def load_model(model_path: str, hf_id: str, dtype: str = "bfloat16", device: str = "cuda"):
    """Load tokenizer and model from a local directory; no network, no quantisation."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if hf_id == REFERENCE_HF_ID:
        from transformers import Gemma3ForConditionalGeneration

        model = Gemma3ForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch_dtype, attn_implementation="eager", local_files_only=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch_dtype, attn_implementation="eager", local_files_only=True
        )
    return tokenizer, model.to(device).eval()


def make_encoder(tokenizer: Any, device: str):
    """Chat-template encoder as in the closed studies: ids, mask, serialized prompt."""

    def encode(text: str):
        serialized = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False
        )
        batch = tokenizer(serialized, add_special_tokens=False, return_tensors="pt")
        return batch["input_ids"].to(device), batch["attention_mask"].to(device), serialized

    return encode


def eos_ids(model: Any) -> list[int]:
    eos = model.generation_config.eos_token_id
    return [eos] if isinstance(eos, int) else list(eos or [])


def count_layers(model: Any) -> tuple[int, str]:
    """Number of decoder blocks and the path they were found at."""
    for base in LAYER_PATHS:
        node: Any = model
        try:
            for part in base.split("."):
                node = getattr(node, part)
            return len(node), base
        except (AttributeError, TypeError):
            continue
    raise CaptureError(f"could not find the decoder blocks; tried {LAYER_PATHS}")


def compare_layers(entry: dict, measured_n_layers: int) -> list[str]:
    """Problems between the layer count written in the configuration and the loaded model."""
    problems = []
    if entry["n_layers"] != measured_n_layers:
        problems.append(
            f"configuration says {entry['n_layers']} layers, the model has {measured_n_layers}: "
            "the layer numbers of the note must be recomputed with the depth rule before the freeze"
        )
    top = max(entry["layers"])
    if top >= measured_n_layers:
        problems.append(f"layer {top} does not exist in a model with {measured_n_layers} layers")
    return problems
