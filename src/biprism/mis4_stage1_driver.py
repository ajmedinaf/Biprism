"""PRE-MIS-004 Stage 1 execution driver (DRAFT, NOT RUN).

Generation (greedy, 16 new tokens) for conditions A, B' and C; layer-17 residual capture at the last prompt
token for B' and C, taken BEFORE generation; run-level status; analysis only after a completed run.
Protocol r2 (frozen), Amendments 1-3. Running this needs the owner's separate approval.

Decisions implemented here:
- Wall-clock cap: RUN_CAP_SECONDS (9,000 s, protocol section 10) from a monotonic timer started BEFORE model
  load, checked before every item. On exceeding it the run stops, outputs and logs are kept, no retry.
- Activations: float32 only; one array per condition (B.npy, C.npy, shape (N, 2560)) plus ids.json.
- n_new_tokens excludes EOS (same rule as stage 0).
- Distractors from the same id set, ITEM_SEED as in stage 0 and calibration.
- Write-once: the run directory and the log must not exist; every file is created with mode 'x'.
- Every exit path writes run-summary.json and closes the log (try/finally).
- Analysis runs only if run-summary.json reports status "completed" with EXPECTED_ANSWERS answers.

Usage (NOT to be executed until approved):
  python -m biprism.mis4_stage1_driver --lab-root <repo-root>
  python -m biprism.mis4_stage1_driver --lab-root <repo-root> --analyse-only
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from biprism import mis4_cal, mis4_stage0 as s0, mis4_stage1 as s1, mis_study as ms

HF_ID = "google/gemma-3-4b-it"
MODEL_DIR = Path("models") / "Gemma-3-4B-IT"
SPLIT = Path("experiments") / "Splits" / "mis4-stage1-ids.json"
DATASET_FILE = Path("dataset") / "NQ-Open" / "nq_open_all_v2.tsv"
RUN_DIR = Path("experiments") / "Runs" / "mis4-stage1"
ANALYSIS = Path("experiments") / "Runs" / "mis4-stage1-analysis.json"  # protocol section 10
LOG = Path("experiments") / "Logs" / "mis4-stage1-run.log"
MAX_NEW_TOKENS = 16  # as stage 0


def _write_new(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def _save_new(path: Path, array: np.ndarray) -> None:
    if array.dtype != np.float32:
        raise TypeError(f"activations must be float32, got {array.dtype}")
    with path.open("xb") as handle:
        np.save(handle, array)


def run(lab_root: Path) -> dict:
    """Generate and capture. Returns the run summary; never runs analysis."""
    start = time.monotonic()  # started before model load: the cap covers load too
    run_dir = lab_root / RUN_DIR
    log_path = lab_root / LOG
    if run_dir.exists() or log_path.exists():
        raise SystemExit("run directory or log already exists; write-once, no overwrite")
    run_dir.mkdir(parents=True)
    (run_dir / "activations").mkdir()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("x", encoding="utf-8")

    summary: dict = {"status": "error", "cap_s": s1.RUN_CAP_SECONDS, "items_complete": 0,
                     "answers_written": 0, "failures": [], "error": None, "elapsed_s": None,
                     "host": platform.node(), "python": platform.python_version()}
    answers: list[dict] = []
    keep_ids: list[str] = []
    resid_b: list[np.ndarray] = []
    resid_c: list[np.ndarray] = []

    def say(msg: str) -> None:
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        log.flush()

    try:
        from biprism.data import load_rows
        from biprism.modelio import eos_ids, load_model, make_encoder

        say("run mis4-stage1 start")
        split = json.loads((lab_root / SPLIT).read_text(encoding="utf-8"))
        ids = split["ids"]
        if len(ids) != s1.EXPECTED_ITEMS or len(set(ids)) != s1.EXPECTED_ITEMS:
            summary["status"] = "invalid_split"
            say("invalid split: must contain 7,500 distinct ids")
            return summary

        rows = {r["row_id"]: r for r in load_rows("nqopen", lab_root / DATASET_FILE)}
        items = {rid: ms.mc_item(rows, rid, ids, s0.ITEM_SEED) for rid in ids}

        tokenizer, model = load_model(str(lab_root / MODEL_DIR), HF_ID, dtype="bfloat16", device="cuda")
        encode = make_encoder(tokenizer, "cuda")
        eos = eos_ids(model)
        say(f"model loaded at {time.monotonic() - start:.1f} s")

        status = None
        for idx, rid in enumerate(ids):
            if time.monotonic() - start > s1.RUN_CAP_SECONDS:
                status = "stopped_cap"
                say(f"cap exceeded before item {idx} ({rid}); stopping, no retry")
                break
            item = items[rid]
            qtok = s1.question_token_count(tokenizer, rows[rid]["question"])
            n_gold = len(json.loads(rows[rid]["possible_answers"]))
            group = rows[rid]["group"]
            per: dict[str, dict] = {}
            try:
                for cond in ("A", "B", "C"):
                    prompt = mis4_cal.prompt_cal(cond, item["stem"])
                    tok, mask, _serialized = encode(prompt)
                    n_prompt = int(tok.shape[1])
                    if cond in ("B", "C"):
                        # residual FIRST, before any generation for this prompt (should-fix 2)
                        per[cond + "_resid"] = s1.residual_last_prompt_token(model, tokenizer, encode, prompt)
                    with torch.inference_mode():
                        gen = model.generate(input_ids=tok, attention_mask=mask, do_sample=False,
                                             max_new_tokens=MAX_NEW_TOKENS, eos_token_id=eos)
                    new_ids = gen[0, n_prompt:].tolist()
                    ended = bool(eos) and new_ids[-1:] != [] and new_ids[-1] in eos
                    answer_ids = new_ids[:-1] if ended else new_ids  # EOS excluded
                    text = tokenizer.decode(answer_ids, skip_special_tokens=True)
                    per[cond] = {"text": text, "letter": ms.parse_letter(text), "n_new": len(answer_ids),
                                 "n_prompt": n_prompt, "ended": ended}
            except Exception as exc:  # stop rule: record, stop, no retry (protocol section 9)
                summary["failures"].append(f"{rid}: {type(exc).__name__}: {exc}")
                say(f"FAILURE at item {idx} ({rid}): {exc}; stopping")
                status = "stopped_failure"
                break

            pv = {"A": "mc-A-1", "B": mis4_cal.PROMPT_BM_VERSION, "C": s0.PROMPT_C_VERSION}
            for cond in ("A", "B", "C"):
                d = per[cond]
                answers.append({
                    "row_id": rid, "condition": cond, "prompt_version": pv[cond], "answer": d["text"],
                    "letter": d["letter"], "key": item["key"], "n_prompt_tokens": d["n_prompt"],
                    "n_new_tokens": d["n_new"], "stopped_by_eos": d["ended"],
                    "question_tokens": qtok, "n_gold": n_gold, "group": group, "options": item["options"],
                })
            resid_b.append(per["B_resid"])
            resid_c.append(per["C_resid"])
            keep_ids.append(rid)
            if idx % 250 == 0:
                say(f"progress {idx}/{len(ids)} at {time.monotonic() - start:.1f} s")

        if status is None:
            status = "completed" if len(keep_ids) == s1.EXPECTED_ITEMS and not summary["failures"] else "incomplete"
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
        summary["answers_written"] = len(answers)
        _write_new(run_dir / "answers.jsonl",
                   "".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers))
        if keep_ids:
            _save_new(run_dir / "activations" / "B.npy", np.stack(resid_b).astype(np.float32))
            _save_new(run_dir / "activations" / "C.npy", np.stack(resid_c).astype(np.float32))
        _write_new(run_dir / "activations" / "ids.json",
                   json.dumps({"row_ids": keep_ids, "layer": s1.LAYER, "dtype": "float32"}, indent=2))
        say(f"run summary: status={summary['status']} elapsed={summary['elapsed_s']} s")
        _write_new(run_dir / "run-summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
        log.close()


def analyse(lab_root: Path) -> dict:
    """Second step, only for a completed run: build records, apply gates, write analysis once."""
    from biprism.data import load_rows

    run_dir = lab_root / RUN_DIR
    summary = json.loads((run_dir / "run-summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed":
        raise SystemExit(f"run status is {summary['status']!r}; analysis is not run")
    answers = [json.loads(line) for line in (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(answers) != s1.EXPECTED_ANSWERS:
        raise SystemExit(f"expected {s1.EXPECTED_ANSWERS} answers, found {len(answers)}")

    by: dict[str, dict[str, dict]] = {}
    for a in answers:
        by.setdefault(a["row_id"], {})[a["condition"]] = a
    manifest = json.loads((run_dir / "activations" / "ids.json").read_text(encoding="utf-8"))
    rb = np.load(run_dir / "activations" / "B.npy")
    rc = np.load(run_dir / "activations" / "C.npy")
    if rb.shape != (s1.EXPECTED_ITEMS, s1.RESID_DIM) or rc.shape != rb.shape:
        raise SystemExit(f"activation shapes {rb.shape}, {rc.shape} do not match the protocol")

    records = []
    for i, rid in enumerate(manifest["row_ids"]):
        conds = by[rid]
        records.append({
            "row_id": rid, "group": conds["A"]["group"], "key": conds["A"]["key"],
            "letters": {c: conds[c]["letter"] for c in ("A", "B", "C")},
            "text": {c: conds[c]["answer"] for c in ("A", "B", "C")},
            "n_new": {c: conds[c]["n_new_tokens"] for c in ("A", "B", "C")},
            "question_tokens": conds["A"]["question_tokens"], "n_gold": conds["A"]["n_gold"],
            "resid_b": rb[i], "resid_c": rc[i],
        })
    result = s1.run_analysis(records, run_ok=(summary["status"] == "completed"
                                              and len(answers) == s1.EXPECTED_ANSWERS))
    result["run_summary"] = {k: summary[k] for k in ("status", "items_complete", "answers_written", "elapsed_s")}
    with (lab_root / ANALYSIS).open("x", encoding="utf-8") as handle:  # write-once
        json.dump(result, handle, indent=2, default=float, ensure_ascii=False)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", required=True, type=Path)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.analyse_only:
        summary = run(args.lab_root)
        print(f"run status: {summary['status']}")
        if summary["status"] != "completed":
            return 1  # stop: no analysis after a non-completed run
    analyse(args.lab_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
