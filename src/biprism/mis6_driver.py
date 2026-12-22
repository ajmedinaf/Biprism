"""PRE-MIS-006 (Line 1 baselines) generation and capture driver. NOT RUN.

Frozen design: ``docs/preregistration/PRE-MIS-006-LINE1-BASELINES-2026-12-22.md`` (revision 3) and
``PRE-MIS-006-AMENDMENT-1-2026-12-22.md`` (5,000 items, cap 18,000 s, greedy answer, output features and
readout from ``biprism.answers.answer_one``). For each item of ``experiments/Splits/mis6-line1-ids.json``:

- the greedy answer, its output-side features (M0) and the layer-17 readout at the last prompt token,
  from ``answer_one`` (48 new tokens, the PRE-GEN-001 limit);
- k = 5 sampled answers at temperature 0.7 and top-p 0.95, seed ``SAMPLE_SEED + i``.

Write-once outputs, a wall-clock cap from before model load, and a stop at the first failed item.
Judging (J1, Phi-3.5-mini) and scoring (entailment, analysis) are separate steps (mis6_judge, mis6_analysis).

Usage (only after the owner's approval and the lab run go-ahead):
    python -m biprism.mis6_driver --lab-root <lab-root>
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import traceback
from pathlib import Path

import numpy as np

from biprism.answers import PROMPT_TEMPLATE
from biprism.line1_baselines import K_SAMPLES, SAMPLE_SEED, SAMPLE_TEMPERATURE, SAMPLE_TOP_P

HF_ID = "google/gemma-3-4b-it"
MODEL_DIR = Path("models") / "Gemma-3-4B-IT"
SPLIT = Path("experiments") / "Splits" / "mis6-line1-ids.json"
DATASET_FILE = Path("dataset") / "NQ-Open" / "nq_open_all_v2.tsv"
RUN_DIR = Path("experiments") / "Runs" / "mis6-line1"
LOG = Path("experiments") / "Logs" / "mis6-line1-run.log"
LAYER = 17
RESID_DIM = 2560
MAX_NEW_TOKENS = 48  # PRE-GEN-001, configs/gen_study_1.toml
N_ITEMS = 5000  # amendment 1
RUN_CAP_SECONDS = 18000  # amendment 1


def sample_seed(index: int) -> int:
    """Seed for question number ``index`` in the frozen id order."""
    if index < 0:
        raise ValueError("index must be non-negative")
    return SAMPLE_SEED + index


def make_record(
    row_id: str, index: int, greedy: str, samples: list[str], features: dict | None = None
) -> list[dict]:
    """answers.jsonl records: the greedy answer (with its output features) and the k samples."""
    if len(samples) != K_SAMPLES:
        raise ValueError(f"expected {K_SAMPLES} samples for {row_id}, got {len(samples)}")
    out = [
        {
            "row_id": row_id,
            "index": index,
            "kind": "greedy",
            "sample": -1,
            "answer": greedy,
            "features": features or {},
            "seed": None,
            "prompt_template": PROMPT_TEMPLATE,
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": 0.0,
        }
    ]
    for j, text in enumerate(samples):
        out.append(
            {
                "row_id": row_id,
                "index": index,
                "kind": "sample",
                "sample": j,
                "answer": text,
                "features": {},
                "seed": sample_seed(index),
                "prompt_template": PROMPT_TEMPLATE,
                "max_new_tokens": MAX_NEW_TOKENS,
                "temperature": SAMPLE_TEMPERATURE,
                "top_p": SAMPLE_TOP_P,
            }
        )
    return out


def _write_new(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def _save_new(path: Path, array: np.ndarray) -> None:
    if array.dtype != np.float32:
        raise TypeError(f"activations must be float32, got {array.dtype}")
    with path.open("xb") as handle:
        np.save(handle, array)


def run(lab_root: Path) -> dict:
    """Greedy pass with features and readout, then sampling. Returns the run summary. No judging here."""
    start = time.monotonic()
    run_dir = lab_root / RUN_DIR
    log_path = lab_root / LOG
    if run_dir.exists() or log_path.exists():
        raise SystemExit("run directory or log already exists; write-once, no overwrite")
    run_dir.mkdir(parents=True)
    (run_dir / "activations").mkdir()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("x", encoding="utf-8")

    summary: dict = {
        "status": "error",
        "cap_s": RUN_CAP_SECONDS,
        "items_complete": 0,
        "records_written": 0,
        "failures": [],
        "error": None,
        "elapsed_s": None,
        "host": platform.node(),
        "python": platform.python_version(),
    }
    records: list[dict] = []
    keep_ids: list[str] = []
    readout: list[np.ndarray] = []

    def say(msg: str) -> None:
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        log.flush()

    try:
        from biprism.answers import answer_one
        from biprism.data import load_rows
        from biprism.modelio import eos_ids, load_model, make_encoder

        say("run mis6-line1 start")
        ids = json.loads((lab_root / SPLIT).read_text(encoding="utf-8"))["ids"]
        if len(ids) != N_ITEMS or len(set(ids)) != N_ITEMS:
            summary["status"] = "invalid_split"
            say(f"invalid split: must contain {N_ITEMS} distinct ids")
            return summary
        rows = {r["row_id"]: r for r in load_rows("nqopen", lab_root / DATASET_FILE)}
        tokenizer, model = load_model(
            str(lab_root / MODEL_DIR), HF_ID, dtype="bfloat16", device="cuda"
        )
        encode = make_encoder(tokenizer, "cuda")
        decode = lambda token_ids: tokenizer.decode(token_ids, skip_special_tokens=True).strip()  # noqa: E731
        eos = eos_ids(model)
        say(f"model loaded at {time.monotonic() - start:.1f} s")

        import torch

        status = None
        for idx, rid in enumerate(ids):
            if time.monotonic() - start > RUN_CAP_SECONDS:
                status = "stopped_cap"
                say(f"cap exceeded before item {idx} ({rid}); stopping, no retry")
                break
            question = rows[rid]["question"]
            try:
                greedy_rec, vectors = answer_one(
                    model, encode, decode, question, LAYER, MAX_NEW_TOKENS, eos
                )
                prompt = PROMPT_TEMPLATE.format(question=question)
                tok, mask, _ = encode(prompt)
                n_prompt = int(tok.shape[1])
                torch.manual_seed(sample_seed(idx))
                with torch.inference_mode():
                    sampled = model.generate(
                        input_ids=tok,
                        attention_mask=mask,
                        do_sample=True,
                        temperature=SAMPLE_TEMPERATURE,
                        top_p=SAMPLE_TOP_P,
                        num_return_sequences=K_SAMPLES,
                        max_new_tokens=MAX_NEW_TOKENS,
                        eos_token_id=eos,
                    )
                texts = [decode(row[n_prompt:].tolist()) for row in sampled]
                records.extend(
                    make_record(rid, idx, greedy_rec["answer"], texts, greedy_rec["features"])
                )
                readout.append(vectors["prompt_last"].astype(np.float32))
            except Exception as exc:  # stop rule: record, stop, no retry
                summary["failures"].append(f"{rid}: {type(exc).__name__}: {exc}")
                say(f"FAILURE at item {idx} ({rid}): {exc}; stopping")
                status = "stopped_failure"
                break
            keep_ids.append(rid)
            if idx % 250 == 0:
                say(f"progress {idx}/{len(ids)} at {time.monotonic() - start:.1f} s")

        if status is None:
            status = (
                "completed"
                if len(keep_ids) == N_ITEMS and not summary["failures"]
                else "incomplete"
            )
        summary["status"] = status
        say(f"generation loop ended: status={status}, items={len(keep_ids)}")
        return summary
    except Exception:
        summary["status"] = "error"
        summary["error"] = traceback.format_exc()
        say("ERROR outside the item loop; see run-summary.json")
        return summary
    finally:
        summary["elapsed_s"] = round(time.monotonic() - start, 2)
        summary["items_complete"] = len(keep_ids)
        summary["records_written"] = len(records)
        _write_new(
            run_dir / "answers.jsonl",
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        )
        if keep_ids:
            _save_new(
                run_dir / "activations" / f"L{LAYER}.npy", np.stack(readout).astype(np.float32)
            )
        _write_new(
            run_dir / "activations" / "ids.json",
            json.dumps(
                {
                    "row_ids": keep_ids,
                    "layer": LAYER,
                    "dtype": "float32",
                    "dim": RESID_DIM,
                    "vector": "prompt_last",
                },
                indent=2,
            ),
        )
        say(f"run summary: status={summary['status']} elapsed={summary['elapsed_s']} s")
        _write_new(run_dir / "run-summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
        log.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(run(args.lab_root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
