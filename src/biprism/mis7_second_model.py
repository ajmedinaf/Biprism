"""PRE-MIS-007: replication of the Line 2 Stage 1 test on a second open model (Qwen3-4B).

Same item format, neutral prompts (``mc-A-1``, ``mc-C-1``), eligibility, M0 features, outcome
models and interval as Stage 1. The frozen Stage 1 functions are imported, never edited. What changes
is written in ``docs/preregistration/PRE-MIS-007-SECOND-MODEL.md``: the model, the layer (depth rule),
the instruction (``mc-B-3``), the sample size, the seeds and the device.

    python -m biprism.mis7_second_model draw     --lab-root .
    python -m biprism.mis7_second_model run      --lab-root . --device cpu
    python -m biprism.mis7_second_model analyse  --lab-root .

``run`` works on ``cpu`` or ``cuda`` (ROCm builds of torch use the name ``cuda``). All outputs are
write-once. torch and transformers are imported inside ``run`` only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import time
import traceback
from pathlib import Path

import numpy as np

HF_ID = "Qwen/Qwen3-4B"
HF_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
MODEL_DIR = Path("models") / "Qwen3-4B"
DATASET_FILE = Path("dataset") / "NQ-Open" / "nq_open_all_v2.tsv"
DATASET_SHA256 = "6f6cd85579737f6efc77cd9fcb0796c65cf003dc1ce973c818fd9126a3b0314b"
SPLIT = Path("experiments") / "Splits" / "mis7-ids.json"
RUN_DIR = Path("experiments") / "Runs" / "mis7-qwen3-4b"
ANALYSIS = Path("experiments") / "Runs" / "mis7-analysis.json"
N_LAYERS = 36
LAYER = 18  # depth rule of PRE-GEN-001: nearest integer to 0.5 x n_layers
RESID_DIM = 2560
MAX_NEW_TOKENS = 16
N_ITEMS = 1600
BATCH_SIZE = 24
RUN_CAP_SECONDS = 6900
DRAW_SEED = 31415007
SPLIT_SEED = 31415008
BOOT_SEED = 31415009
UNSCORABLE_MAX = 0.05
COMPLETE_MIN = 0.60  # share of items that must be complete, as 4,500 of 7,500 in Stage 1
HELD_ELIGIBLE_MIN = 300
HELD_CLASS_MIN = 75
DEV_CLASS_MIN = 100
CONDITIONS = ("A", "B", "C")
ID_PATTERN = re.compile(r"nqopen-\d{5}")
LETTERS = ("A", "B", "C", "D")


def repo_ids(docs: Path) -> set[str]:
    """Every NQ-Open id named in a file under ``docs``: the draws of the earlier studies."""
    out: set[str] = set()
    for path in sorted(docs.rglob("*")):
        if path.is_file() and path.suffix in {".json", ".jsonl", ".md"}:
            out |= set(ID_PATTERN.findall(path.read_text(encoding="utf-8", errors="replace")))
    return out


def draw(lab_root: Path) -> dict:
    from biprism.data import load_rows
    from biprism.mis4_stage1_draw import eligible_ids
    from biprism.mis5_draw import draw_ids
    from biprism.nqopen import usable_ids

    table = lab_root / DATASET_FILE
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    if digest != DATASET_SHA256:
        raise SystemExit(f"dataset hash {digest} is not the frozen one")
    rows = load_rows("nqopen", table)
    unique = set(usable_ids(rows)[0])
    eligible = [r for r in eligible_ids(rows) if r in unique]
    excluded = repo_ids(lab_root / "docs")
    return {
        "protocol": "PRE-MIS-007-SECOND-MODEL.md",
        "dataset_sha256": digest,
        "draw_seed": DRAW_SEED,
        "n_items": N_ITEMS,
        "eligible_rows": len(eligible),
        "excluded_ids": len(excluded),
        "ids": draw_ids(eligible, excluded, n=N_ITEMS, seed=DRAW_SEED),
    }


def greedy_with_state(
    model, module, prompts: list[list[int]], eos: set[int], max_new: int, pad_id: int
) -> list[tuple[list[int], bool, np.ndarray]]:
    """Greedy decoding of a left-padded batch, with the block output at each last prompt token.

    The states come from the single prefill, so they cannot depend on any generated token. Each
    generated list excludes the end token, as in Stage 1.
    """
    import torch

    width = max(len(p) for p in prompts)
    device = next(model.parameters()).device
    ids = torch.tensor([[pad_id] * (width - len(p)) + p for p in prompts], device=device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    seen: list = []
    handle = module.register_forward_hook(
        lambda _m, _i, out: seen.append(out[0] if isinstance(out, tuple) else out)
    )
    try:
        with torch.inference_mode():
            out = model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=positions,
                use_cache=True,
                logits_to_keep=1,
            )
    finally:
        handle.remove()
    if len(seen) != 1 or tuple(seen[0].shape[:2]) != tuple(ids.shape):
        raise ValueError("capture does not match the prompts")
    states = seen[0][:, width - 1].float().cpu().numpy().astype(np.float32)
    if not np.isfinite(states).all():
        raise ValueError("non-finite state")
    new: list[list[int]] = [[] for _ in prompts]
    ended = [False] * len(prompts)
    with torch.inference_mode():
        for step in range(max_new):
            token = out.logits[:, -1].argmax(dim=-1)
            for i, t in enumerate(token.tolist()):
                if not ended[i]:
                    if t in eos:
                        ended[i] = True
                    else:
                        new[i].append(t)
            if all(ended) or step + 1 == max_new:
                break
            mask = torch.cat([mask, mask.new_ones((len(prompts), 1))], dim=1)
            out = model(
                input_ids=token[:, None],
                attention_mask=mask,
                position_ids=mask.sum(-1, keepdim=True) - 1,
                past_key_values=out.past_key_values,
                use_cache=True,
            )
    return list(zip(new, ended, states, strict=True))


def load_qwen(lab_root: Path, device: str):
    """Tokenizer, model, decoder block, end tokens and an encoder with thinking disabled."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = str(lab_root / MODEL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    model = model.to(device).eval()
    if len(model.model.layers) != N_LAYERS:
        raise ValueError(f"expected {N_LAYERS} layers, got {len(model.model.layers)}")
    eos = model.generation_config.eos_token_id

    def encode(text: str):
        serialized = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        return tokenizer(serialized, add_special_tokens=False)["input_ids"]

    return (
        tokenizer,
        model,
        model.model.layers[LAYER],
        set(eos if isinstance(eos, list) else [eos]),
        encode,
    )


def answer_batch(loaded, batch: list[tuple[dict, dict]]) -> list[tuple[list[dict], dict]]:
    """Records and states of the three conditions for each (row, item) of the batch."""
    from biprism import mis4_stage0 as s0
    from biprism import mis_study as ms

    tokenizer, model, module, eos, encode = loaded
    out: list[tuple[list[dict], dict]] = [([], {}) for _ in batch]
    for cond in CONDITIONS:
        prompts = [encode(s0.prompt(cond, item["stem"])) for _, item in batch]
        results = greedy_with_state(
            model, module, prompts, eos, MAX_NEW_TOKENS, tokenizer.pad_token_id
        )
        for (row, item), prompt, (new, ended, state), (records, states) in zip(
            batch, prompts, results, out, strict=True
        ):
            text = tokenizer.decode(new, skip_special_tokens=True)
            question = tokenizer(row["question"], add_special_tokens=False)["input_ids"]
            states[cond] = state
            records.append(
                {
                    "row_id": row["row_id"],
                    "condition": cond,
                    "answer": text,
                    "letter": ms.parse_letter(text),
                    "key": item["key"],
                    "n_prompt_tokens": len(prompt),
                    "n_new_tokens": len(new),
                    "stopped_by_eos": ended,
                    "question_tokens": len(question),
                    "n_gold": len(json.loads(row["possible_answers"])),
                    "group": row["group"],
                }
            )
    return out


def _write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def run(lab_root: Path, device: str) -> dict:
    """Answer every item once. Stops at the first failure or at the cap; never retries."""
    start = time.monotonic()
    run_dir = lab_root / RUN_DIR
    run_dir.mkdir(parents=True)  # write-once: fails if the run exists
    import torch
    import transformers

    from biprism import mis4_stage0 as s0
    from biprism import mis_study as ms
    from biprism.data import load_rows

    summary: dict = {
        "status": "error",
        "model": HF_ID,
        "revision": HF_REVISION,
        "layer": LAYER,
        "dtype": "bfloat16",
        "batch_size": BATCH_SIZE,
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device != "cpu" else "CPU",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "cap_s": RUN_CAP_SECONDS,
        "error": None,
    }
    records: list[dict] = []
    kept: list[str] = []
    states: dict[str, list[np.ndarray]] = {c: [] for c in CONDITIONS}
    try:
        ids = json.loads((lab_root / SPLIT).read_text(encoding="utf-8"))["ids"]
        rows = {r["row_id"]: r for r in load_rows("nqopen", lab_root / DATASET_FILE)}
        items = {rid: ms.mc_item(rows, rid, ids, s0.ITEM_SEED) for rid in ids}
        loaded = load_qwen(lab_root, device)
        status = "completed"
        for first in range(0, len(ids), BATCH_SIZE):
            if time.monotonic() - start > RUN_CAP_SECONDS:
                status = "stopped_cap"
                break
            chunk = ids[first : first + BATCH_SIZE]
            results = answer_batch(loaded, [(rows[rid], items[rid]) for rid in chunk])
            for rid, (recs, vecs) in zip(chunk, results, strict=True):
                records.extend(recs)
                kept.append(rid)
                for cond in CONDITIONS:
                    states[cond].append(vecs[cond])
            print(f"{len(kept)}/{len(ids)} {time.monotonic() - start:.0f} s", flush=True)
        summary["status"] = status
    except Exception:
        summary["status"] = "stopped_failure"
        summary["error"] = traceback.format_exc()
    finally:
        summary["elapsed_s"] = round(time.monotonic() - start, 2)
        summary["items_complete"] = len(kept)
        summary["answers_written"] = len(records)
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        _write_new(run_dir / "answers.jsonl", body)
        summary["answers_sha256"] = hashlib.sha256(body.encode()).hexdigest()
        summary["activations_sha256"] = {}
        if kept:
            for cond in CONDITIONS:
                path = run_dir / "activations" / f"{cond}.npy"
                path.parent.mkdir(exist_ok=True)
                with path.open("xb") as handle:
                    np.save(handle, np.stack(states[cond]))
                summary["activations_sha256"][cond] = hashlib.sha256(path.read_bytes()).hexdigest()
        _write_new(
            run_dir / "activations" / "ids.json", json.dumps({"row_ids": kept, "layer": LAYER})
        )
        _write_new(run_dir / "run-summary.json", json.dumps(summary, indent=2))
    return summary


def load_run(run_dir: Path) -> tuple[list[dict], dict]:
    """Answers and the arrays of the eligible rows (A and C correct, B' scorable)."""
    from biprism.mis5_driver import build_arrays

    answers = [
        json.loads(line)
        for line in (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    row_ids = json.loads((run_dir / "activations" / "ids.json").read_text(encoding="utf-8"))[
        "row_ids"
    ]
    x_b = np.load(run_dir / "activations" / "B.npy")
    x_c = np.load(run_dir / "activations" / "C.npy")
    return answers, build_arrays(answers, row_ids, x_b, x_c)


def gates(answers: list[dict], arrays: dict, held: np.ndarray, status: str) -> dict[str, bool]:
    n_items = len({a["row_id"] for a in answers})
    share = {
        c: float(np.mean([a["letter"] is None for a in answers if a["condition"] == c]))
        for c in CONDITIONS
    }
    wrong = arrays["wrong"]
    return {
        "G_run": status == "completed",
        "G_unscorable": max(share.values()) <= UNSCORABLE_MAX,
        "G_complete": n_items >= COMPLETE_MIN * N_ITEMS,
        "G_eligible": int(held.sum()) >= HELD_ELIGIBLE_MIN,
        "G_classes": min(int((wrong[held] == v).sum()) for v in (0, 1)) >= HELD_CLASS_MIN,
        "G_dev": min(int((wrong[~held] == v).sum()) for v in (0, 1)) >= DEV_CLASS_MIN,
    }


def run_analysis(answers: list[dict], arrays: dict, status: str) -> dict:
    """The frozen rule of Stage 1 with the seeds and gates of PRE-MIS-007."""
    from biprism import mis4_stage1 as s1
    from biprism.core.metrics import auroc
    from biprism.mis5_stage2 import _choose_c, _fit_logistic, split_groups

    groups, y = arrays["groups"], arrays["wrong"].astype(float)
    held = split_groups(groups, seed=SPLIT_SEED)
    dev = ~held
    checks = gates(answers, arrays, held, status)
    counts = {
        c: {
            "correct": sum(a["letter"] == a["key"] for a in answers if a["condition"] == c),
            "incorrect": sum(
                a["letter"] is not None and a["letter"] != a["key"]
                for a in answers
                if a["condition"] == c
            ),
            "unscorable": sum(a["letter"] is None for a in answers if a["condition"] == c),
        }
        for c in CONDITIONS
    }
    out: dict = {
        "gates": checks,
        "counts": counts,
        "eligible_rows": int(len(y)),
        "eligible_heldout": int(held.sum()),
        "incorrect_heldout": int(y[held].sum()),
        "incorrect_development": int(y[dev].sum()),
        "heldout_groups": int(len(np.unique(groups[held]))),
    }
    if not all(checks.values()):
        out["decision"] = "cannot be established"
        return out

    # ``fit_predict`` with c=None is the unpenalised M0 of Stage 1. A constant column (a model that
    # always answers with one token) is dropped: it carries nothing and makes the fit singular.
    m0 = arrays["m0"][:, arrays["m0"][dev].std(axis=0) > 0]
    p0 = s1.fit_predict(m0[dev], y[dev], m0[held], None)
    preds = {"M0": p0}
    for name, x in (("M1", arrays["x_instructed"]), ("M1c", arrays["x_neutral"])):
        features = np.hstack([m0, x])
        c, _ = s1.choose_c(features[dev], y[dev], groups[dev])
        out[f"C_{name}"] = c
        preds[name] = s1.fit_predict(features[dev], y[dev], features[held], c)
    for name in ("M1", "M1c"):
        point, (lo, hi) = s1.cluster_bootstrap_gain(
            p0, preds[name], y[held], groups[held], seed=BOOT_SEED
        )
        out[f"gain_{name}"] = point
        out[f"gain_{name}_ci95"] = [lo, hi]
    out["scores"] = {
        k: {"brier": s1.brier(p, y[held]), "auroc": auroc(y[held], p), "ece": s1.ece(p, y[held])}
        for k, p in preds.items()
    }
    out["decision"] = "supported" if out["gain_M1_ci95"][0] > s1.GAIN_THRESHOLD else "not supported"
    key = arrays["key"]
    c_key = _choose_c(arrays["x_instructed"][dev], key[dev], groups[dev], multiclass=True)
    probe = _fit_logistic(arrays["x_instructed"][dev], key[dev], c_key)
    out["exploratory_key_probe"] = {
        "C": c_key,
        "heldout_accuracy": float(
            np.mean(probe.predict(arrays["x_instructed"][held]) == key[held])
        ),
        "chance": 0.25,
    }
    return out


def analyse(lab_root: Path) -> dict:
    run_dir = lab_root / RUN_DIR
    summary = json.loads((run_dir / "run-summary.json").read_text(encoding="utf-8"))
    answers, arrays = load_run(run_dir)
    result = run_analysis(answers, arrays, summary["status"])
    result["run"] = summary
    _write_new(lab_root / ANALYSIS, json.dumps(result, indent=2))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("draw", "run", "analyse"))
    parser.add_argument("--lab-root", type=Path, default=Path("."))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.step == "draw":
        payload = draw(args.lab_root)
        _write_new(args.lab_root / SPLIT, json.dumps(payload, indent=2))
        print(f"wrote {len(payload['ids'])} ids")
        return 0
    if args.step == "run":
        summary = run(args.lab_root, args.device)
        print(json.dumps(summary, indent=2))
        return 0 if summary["status"] == "completed" else 1
    print(json.dumps(analyse(args.lab_root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
