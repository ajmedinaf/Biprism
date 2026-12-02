"""Generate one greedy answer per question and record output-side and internal signals.

Heavy libraries are imported inside functions. The model, an ``encode(text)`` callable
(returns ids, mask, serialized prompt) and a ``decode(ids)`` callable are passed in, so
the code is testable with a tiny random model.

Timing is post-answer: the internal vector comes from one teacher-forced pass over
prompt plus answer, at the last answer token (and the mean over answer tokens).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from biprism.baseline import resolve_layer
from biprism.capture import ActivationRecorder, CaptureError, _numpy

PROMPT_TEMPLATE = "Answer the question in one short sentence.\n\n{question}"
PROMPT_VERSION = "prompt-1"


def output_features(logits: Any, answer_ids: list[int]) -> dict[str, float]:
    """Single-pass output-side features from teacher-forced logits.

    ``logits`` has shape [n_answer, vocab]: row ``i`` predicts ``answer_ids[i]``.
    """
    np = _numpy()
    x = logits.astype(np.float64)
    x = x - x.max(axis=1, keepdims=True)
    logp = x - np.log(np.exp(x).sum(axis=1, keepdims=True))
    chosen = logp[np.arange(len(answer_ids)), answer_ids]
    p = np.exp(logp)
    entropy = -(p * logp).sum(axis=1)
    top2 = np.sort(logp, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    return {
        "n_answer_tokens": float(len(answer_ids)),
        "mean_logprob": float(chosen.mean()),
        "min_logprob": float(chosen.min()),
        "mean_entropy": float(entropy.mean()),
        "mean_margin": float(margin.mean()),
        "first_token_logprob": float(chosen[0]),
    }


def answer_one(
    model: Any,
    encode: Any,
    decode: Any,
    question: str,
    layer: int,
    max_new_tokens: int = 48,
    eos_token_ids: list[int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (record, vectors) for one question. Greedy decoding, batch size 1."""
    import torch

    np = _numpy()
    ids, mask, _ = encode(PROMPT_TEMPLATE.format(question=question))
    n_prompt = int(ids.shape[1])
    with torch.inference_mode():
        out = model.generate(
            input_ids=ids,
            attention_mask=mask,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_ids,
        )
    full = out[:, :]
    new_ids = full[0, n_prompt:].tolist()
    ended = bool(eos_token_ids) and new_ids[-1:] != [] and new_ids[-1] in eos_token_ids
    answer_ids = new_ids[:-1] if ended else new_ids
    if not answer_ids:
        raise CaptureError("empty answer")
    # teacher-forced pass over prompt + answer (without a final EOS) with a read-only hook
    seq = full[:, : n_prompt + len(answer_ids)]
    module, _ = resolve_layer(model, layer)
    recorder = ActivationRecorder()
    recorder.attach(module)
    try:
        with torch.inference_mode():
            result = model(input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False)
    finally:
        recorder.remove()
    residual = recorder.single()[0].astype(np.float32)  # [seq, hidden]
    logits = result.logits[0, n_prompt - 1 : n_prompt - 1 + len(answer_ids)]
    feats = output_features(logits.detach().float().cpu().numpy(), answer_ids)
    record = {
        "answer": decode(answer_ids),
        "n_prompt_tokens": n_prompt,
        "stopped_by_eos": ended,
        "features": feats,
    }
    vectors = {
        "last": residual[-1],
        "mean": residual[n_prompt:].mean(axis=0),
        "prompt_last": residual[n_prompt - 1],  # question-time state, before any answer token
    }
    return record, vectors


def run_answers(
    model: Any,
    encode: Any,
    decode: Any,
    rows: list[dict],
    layer: int,
    out_dir: str | Path,
    max_new_tokens: int = 48,
    eos_token_ids: list[int] | None = None,
) -> int:
    """Answer every row; write ``answers.jsonl`` and ``vectors.npz``. Never overwrites."""
    np = _numpy()
    out = Path(out_dir)
    jsonl, npz = out / "answers.jsonl", out / "vectors.npz"
    if jsonl.exists() or npz.exists():
        raise CaptureError(f"answers already exist in {out}")
    out.mkdir(parents=True, exist_ok=True)
    last, mean, prompt_last, ids = [], [], [], []
    with jsonl.open("w", encoding="utf-8") as handle:
        for row in rows:
            record, vec = answer_one(
                model, encode, decode, row["question"], layer, max_new_tokens, eos_token_ids
            )
            record["row_id"] = row["row_id"]
            record["prompt_version"] = PROMPT_VERSION
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            last.append(vec["last"])
            mean.append(vec["mean"])
            prompt_last.append(vec["prompt_last"])
            ids.append(row["row_id"])
    np.savez(
        npz,
        row_ids=np.array(ids),
        last=np.stack(last),
        mean=np.stack(mean),
        prompt_last=np.stack(prompt_last),
    )
    return len(ids)
