"""Batched generation for the staged runner on a loaded Hugging Face model.

One ``generate`` call gives the greedy answer, the output features and the residual at the last
prompt token, so no second forward pass is needed and only one vector per prompt is kept.
Batches are padded on the left, so the last prompt token is always at position -1.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from biprism.runner.config import RunnerError

LOGPROB_SIGNALS = (
    "n_answer_tokens",
    "mean_logprob",
    "min_logprob",
    "mean_entropy",
    "mean_margin",
    "first_token_logprob",
)


def step_features(logits: Any, ids: list[int]) -> dict[str, float]:
    """Output features from ``[steps, vocab]`` logits, where row i produced ``ids[i]``."""
    import torch

    logp = torch.log_softmax(logits[: len(ids)].float(), dim=-1)
    chosen = logp[torch.arange(len(ids)), torch.tensor(ids, device=logp.device)]
    entropy = -(logp.exp() * logp).nan_to_num(0.0).sum(dim=-1)
    top = logp.topk(2, dim=-1).values
    return {
        "n_answer_tokens": float(len(ids)),
        "mean_logprob": float(chosen.mean()),
        "min_logprob": float(chosen.min()),
        "mean_entropy": float(entropy.mean()),
        "mean_margin": float((top[:, 0] - top[:, 1]).mean()),
        "first_token_logprob": float(chosen[0]),
    }


class HFGenerator:
    """White-box backend: answers, output features, P(True) and hidden states."""

    capabilities = frozenset({"generate", "logprobs", "hidden_states"})

    def __init__(self, tokenizer: Any, model: Any, layer: int, device: str = "cpu") -> None:
        from biprism.core.modelio import eos_ids

        self.tokenizer, self.model, self.layer, self.device = tokenizer, model, layer, device
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.eos = eos_ids(model)

    @classmethod
    def from_directory(cls, model_dir, hf_id, layer, device="cuda", dtype="bfloat16"):
        from biprism.core.modelio import load_model

        tokenizer, model = load_model(str(model_dir), hf_id, dtype=dtype, device=device)
        return cls(tokenizer, model, layer, device)

    def encode(self, prompts: list[str]) -> tuple[Any, Any]:
        import torch

        from biprism.core.capture import pad_batch

        rows = []
        for text in prompts:
            serialized = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False
            )
            rows.append(list(self.tokenizer(serialized, add_special_tokens=False)["input_ids"]))
        ids, mask = pad_batch(rows, self.pad_id, "left")
        return torch.tensor(ids, device=self.device), torch.tensor(mask, device=self.device)

    def _recorder(self, store: list) -> Any:
        from biprism.baseline import resolve_layer

        def hook(_module, _inputs, output):
            if not store:  # the prefill is the first call; later calls are single new tokens
                hidden = output[0] if isinstance(output, tuple) else output
                store.append(hidden[:, -1].detach().float().cpu().numpy())

        return resolve_layer(self.model, self.layer)[0].register_forward_hook(hook)

    def _cut(self, new: list[int]) -> tuple[list[int], bool]:
        for i, token in enumerate(new):
            if token in self.eos:
                return new[:i], True
        return new, False

    def _text(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip()

    def greedy(self, prompts: list[str], max_new_tokens: int) -> list[dict[str, Any]]:
        """One batch. Each row has answer, features, state, n_prompt_tokens and ended."""
        import torch

        ids, mask = self.encode(prompts)
        store: list[np.ndarray] = []
        handle = self._recorder(store)
        try:
            with torch.inference_mode():
                out = self.model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=self.eos or None,
                    pad_token_id=self.pad_id,
                    return_dict_in_generate=True,
                    output_logits=True,
                )
        finally:
            handle.remove()
        rows = []
        for i in range(len(prompts)):
            new, ended = self._cut(out.sequences[i, ids.shape[1] :].tolist())
            logits = torch.stack([step[i] for step in out.logits[: len(new)]]) if new else None
            rows.append(
                {
                    "answer": self._text(new),
                    "features": step_features(logits, new) if new else None,
                    "state": store[0][i],
                    "n_prompt_tokens": int(mask[i].sum()),
                    "ended": ended,
                }
            )
        return rows

    def sample(self, prompt: str, k: int, seed: int, max_new_tokens: int, temperature, top_p):
        """``k`` sampled answers from one call, with one seed for the question."""
        import torch

        ids, mask = self.encode([prompt])
        torch.manual_seed(seed)
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=ids,
                attention_mask=mask,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=k,
                max_new_tokens=max_new_tokens,
                eos_token_id=self.eos or None,
                pad_token_id=self.pad_id,
            )
        return [self._text(self._cut(row[ids.shape[1] :].tolist())[0]) for row in out]

    def _last(self, prompts: list[str]) -> tuple[Any, np.ndarray]:
        import torch

        ids, mask = self.encode(prompts)
        store: list[np.ndarray] = []
        handle = self._recorder(store)
        try:
            with torch.inference_mode():
                out = self.model(
                    input_ids=ids,
                    attention_mask=mask,
                    position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
                    use_cache=False,
                    logits_to_keep=1,
                )
        finally:
            handle.remove()
        return out.logits[:, -1].float(), store[0]

    def states(self, prompts: list[str]) -> np.ndarray:
        return self._last(prompts)[1]

    def p_true(self, prompts: list[str], yes: str, no: str) -> list[float]:
        """Logit of ``yes`` minus logit of ``no`` at the first reply position."""
        ids = []
        for word in (yes, no):
            token = self.tokenizer(word, add_special_tokens=False)["input_ids"]
            if len(token) != 1:
                raise RunnerError(f"{word!r} is not a single token")
            ids.append(token[0])
        logits, _ = self._last(prompts)
        return (logits[:, ids[0]] - logits[:, ids[1]]).tolist()
