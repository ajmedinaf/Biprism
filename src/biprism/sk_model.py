"""PRE-MIS-008: the forward passes. Heavy imports inside; batch size one throughout.

States are block outputs (residual stream). The disruption adds ``alpha * v`` to the output of one
block while an answer token is being fed, never during the prompt or the follow-up turn.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from biprism.core.modelio import count_layers
from biprism.sk_data import PTRUE_FOLLOWUP

LAYERS = tuple(range(8, 25))


class Probe:
    """Records block outputs and, when armed, disrupts one block."""

    def __init__(self, model: Any, layers: tuple[int, ...] = LAYERS) -> None:
        _, path = count_layers(model)
        node = model
        for part in path.split("."):
            node = getattr(node, part)
        self.layers = layers
        self.seen: dict[int, Any] = {}
        self.layer_d: int | None = None
        self.vector = None
        self._handles = [node[i].register_forward_hook(self._hook(i)) for i in layers]

    def _hook(self, index: int):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if index == self.layer_d and self.vector is not None:
                hidden = hidden + self.vector.to(hidden.dtype)
            self.seen[index] = hidden
            if isinstance(output, tuple):
                return (hidden, *output[1:])
            return hidden

        return hook

    def states(self, position: int) -> np.ndarray:
        """``[layers, dim]`` of the latest forward pass at one position."""
        return np.stack(
            [self.seen[i][0, position].float().cpu().numpy() for i in self.layers]
        ).astype(np.float32)

    def arm(self, layer: int, vector) -> None:
        if layer not in self.layers:
            raise ValueError(f"layer {layer} is not hooked")
        self.layer_d, self.vector = layer, vector

    def disarm(self) -> None:
        self.layer_d, self.vector = None, None

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()


def unit_vector(seed: tuple[int, ...], dim: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(dim)
    return (v / np.linalg.norm(v)).astype(np.float32)


class Runner:
    """``encode(text)`` gives ``(ids, mask, serialized)``; ``followup_ids`` is the second turn."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        encode: Any,
        followup_ids,
        eos: set[int],
        true_id: int,
        false_id: int,
    ) -> None:
        self.model, self.tokenizer, self.encode = model, tokenizer, encode
        self.followup_ids, self.eos = followup_ids, eos
        self.true_id, self.false_id = true_id, false_id
        self.probe = Probe(model)

    def _forward(self, ids, cache=None, use_cache: bool = False, hidden: bool = False):
        import torch

        with torch.inference_mode():
            return self.model(
                input_ids=ids,
                past_key_values=cache,
                use_cache=use_cache,
                output_hidden_states=hidden,
            )

    def _ids(self, tokens: list[int]):
        import torch

        return torch.tensor([tokens], device=self.model.device, dtype=torch.long)

    def margin(self, logits) -> float:
        """True logit minus False logit, the SQ4 report (amendment 4)."""
        return float(logits[self.true_id].float() - logits[self.false_id].float())

    def generate(
        self, prompt: list[int], max_new: int, sampler=None, disrupt: tuple[int, Any] | None = None
    ) -> dict:
        """Greedy (or sampled) answer. With ``disrupt = (layer, vector)`` every answer token is
        fed under the disruption; the prompt pass is not. The cache of prompt and answer is kept."""
        import torch

        out = self._forward(self._ids(prompt), use_cache=True)
        cache, logits = out.past_key_values, out.logits[0, -1].float()
        tokens: list[int] = []
        logprobs: list[float] = []
        dists: list[np.ndarray] = []
        first_entropy = 0.0
        norms = None
        truncated = True
        try:
            while True:
                logp = torch.log_softmax(logits, -1)
                if not tokens:
                    first_entropy = float(-(logp.exp() * logp).sum())
                token = int(logits.argmax()) if sampler is None else sampler(logits)
                if token in self.eos:
                    truncated = False
                    break
                if len(tokens) == max_new:
                    break
                tokens.append(token)
                logprobs.append(float(logp[token]))
                if disrupt:
                    dists.append(logp.cpu().numpy().astype(np.float32))
                    self.probe.arm(*disrupt)
                out = self._forward(self._ids([token]), cache=cache, use_cache=True)
                self.probe.disarm()
                cache, logits = out.past_key_values, out.logits[0, -1].float()
                if disrupt:
                    norms = np.linalg.norm(self.probe.states(-1), axis=1)
        finally:
            self.probe.disarm()
        return {
            "tokens": tokens,
            "logprobs": logprobs,
            "first_entropy": first_entropy,
            "truncated": truncated,
            "cache": cache,
            "dists": dists,
            "last_norms": norms,
            "text": self.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
        }

    def cached_margin(self, cache) -> float:
        """Report after a generation: the follow-up turn on the kept cache, no disruption.
        The cache is consumed."""
        out = self._forward(self._ids(self.followup_ids), cache=cache, use_cache=True)
        return self.margin(out.logits[0, -1])

    def replay(
        self,
        prompt: list[int],
        answer: list[int],
        question_span: tuple[int, int],
        dists: bool = False,
    ) -> dict:
        """One clean pass over prompt, answer and follow-up: report, positions P1 to P3, the
        mean-pooled embeddings of the question and the clean answer distributions."""
        import torch

        ids = prompt + answer + self.followup_ids
        out = self._forward(self._ids(ids), hidden=True)
        n, start = len(answer), len(prompt)
        result = {
            "margin": self.margin(out.logits[0, -1]),
            "p1": self.probe.states(start - 1),
            "layer0": out.hidden_states[0][0, question_span[0] : question_span[1]]
            .float()
            .mean(0)
            .cpu()
            .numpy()
            .astype(np.float32),
            "clean_dists": [
                torch.log_softmax(out.logits[0, start - 1 + i].float(), -1).cpu().numpy()
                for i in range(n if dists else 0)
            ],
        }
        if n:
            result["p2"] = self.probe.states(start + n // 2)
            result["p3"] = self.probe.states(start + n - 1)
        return result


def ptrue(margin: float) -> float:
    """Probability of True over the pair (True, False): the B3 baseline and the no-op gate."""
    return float(1.0 / (1.0 + np.exp(-margin)))


def kl_stats(disrupted: list[np.ndarray], clean: list[np.ndarray]) -> tuple[float, float]:
    """Mean and maximum per-token KL(disrupted || clean) over the answer."""
    if not disrupted:
        return 0.0, 0.0
    values = [float(np.sum(np.exp(p) * (p - q))) for p, q in zip(disrupted, clean, strict=True)]
    return float(np.mean(values)), float(np.max(values))


def followup_suffix(tokenizer: Any) -> list[int]:
    """Token ids that close the model turn and open the P(True) turn, taken from the chat template."""
    marker = "\u241f"
    text = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": marker},
            {"role": "user", "content": PTRUE_FOLLOWUP},
        ],
        add_generation_prompt=True,
        tokenize=False,
    )
    return tokenizer(text.split(marker, 1)[1], add_special_tokens=False)["input_ids"]


def question_span(tokenizer: Any, serialized: str, question: str) -> tuple[int, int]:
    """Token positions of the question inside the serialized prompt."""
    start = serialized.rfind(question.strip())
    if start < 0:
        raise ValueError("question not found in the prompt")
    end = start + len(question.strip())
    offsets = tokenizer(serialized, add_special_tokens=False, return_offsets_mapping=True)[
        "offset_mapping"
    ]
    inside = [i for i, (a, b) in enumerate(offsets) if b > start and a < end]
    return inside[0], inside[-1] + 1
