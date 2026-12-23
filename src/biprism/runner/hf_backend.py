"""Hugging Face backend: batched activation capture and sampled answers.

Torch and transformers are imported only when a model is loaded, so this module imports on a
machine without them. ``biprism.core`` supplies the padding, readout and intervention helpers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from biprism.core.capture import ActivationRecorder, pad_batch, unpad_rows
from biprism.runner.config import RunnerConfig, RunnerError

Loader = Callable[[RunnerConfig], tuple[Any, Any]]


def default_loader(
    config: RunnerConfig, model_dir: str, device: str, dtype: str
) -> tuple[Any, Any]:
    from biprism.core.modelio import load_model

    return load_model(model_dir, config.model_id, dtype=dtype, device=device)


class HFBackend:
    """Wraps a loaded causal LM. ``tokenizer`` and ``model`` are injectable for tests."""

    def __init__(
        self, config: RunnerConfig, tokenizer: Any, model: Any, device: str = "cpu"
    ) -> None:
        if tokenizer is None or model is None:
            raise RunnerError("a tokenizer and a model are required")
        self.config = config
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.padding_side = "right"
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    @classmethod
    def from_directory(
        cls, config: RunnerConfig, model_dir: str, device: str = "cuda", dtype: str = "bfloat16"
    ) -> HFBackend:
        tokenizer, model = default_loader(config, model_dir, device, dtype)
        return cls(config, tokenizer, model, device=device)

    def _encode(self, prompts: list[str]) -> tuple[list[list[int]], list[list[int]]]:
        """Chat-template token ids, padded as a batch on the configured side."""
        rows = []
        for text in prompts:
            serialized = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False
            )
            ids = self.tokenizer(serialized, add_special_tokens=False)["input_ids"]
            rows.append(list(ids))
        return pad_batch(rows, self.pad_id, self.padding_side)

    def capture_rows(self, prompts: list[str], batch_size: int = 1) -> list[np.ndarray]:
        """Residual-stream activations at the configured layer, one ``[n_real, hidden]`` array per prompt."""
        import torch

        from biprism.baseline import resolve_layer

        if batch_size < 1:
            raise RunnerError("batch_size must be at least 1")
        out: list[np.ndarray] = []
        layer_module, _ = resolve_layer(self.model, self.config.layer)
        recorder = ActivationRecorder()
        recorder.attach(layer_module)
        try:
            for start in range(0, len(prompts), batch_size):
                chunk = prompts[start : start + batch_size]
                ids, mask = self._encode(chunk)
                recorder.captures.clear()
                input_ids = torch.tensor(ids, device=self.device)
                attention = torch.tensor(mask, device=self.device)
                with torch.no_grad():
                    self.model(input_ids=input_ids, attention_mask=attention)
                out.extend(unpad_rows(recorder.single(), mask))
        finally:
            recorder.remove()
        return out

    def sample_answers(self, prompt: str, k: int, seed: int, max_new_tokens: int = 48) -> list[str]:
        """``k`` sampled answers for one prompt (temperature 0.7, top-p 0.95), seeded per sample."""
        import torch

        ids, mask = self._encode([prompt])
        answers = []
        for i in range(k):
            torch.manual_seed(seed + i)
            with torch.no_grad():
                generated = self.model.generate(
                    input_ids=torch.tensor(ids, device=self.device),
                    attention_mask=torch.tensor(mask, device=self.device),
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.pad_id,
                )
            new = generated[0, len(ids[0]) :]
            answers.append(self.tokenizer.decode(new, skip_special_tokens=True).strip())
        return answers
