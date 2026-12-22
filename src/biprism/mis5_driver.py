"""PRE-MIS-005 (Stage 2) execution driver: generation and capture on the lab machine (NOT RUN).

Same design as the Stage 1 driver (``biprism.mis4_stage1_driver``) on the Stage 2 item list:
conditions A, B' and C; greedy generation of 16 new tokens; layer-17 residual at the last prompt token
for B' and C, taken before generation; write-once outputs; a wall-clock cap from before the model load.

Analysis follows PRE-MIS-005 section 6 through ``biprism.mis5_stage2.run_stage2``. Eligibility is the
Stage 1 rule (A and C both correct, protocol v3 section 5b). PRE-MIS-005 does not restate that rule; the
owner must confirm it, or add a dated amendment, before any run. See the report that accompanies this file.

Usage (only after the owner approves the run):
    python -m biprism.mis5_driver --lab-root <lab-root>             # generate and capture
    python -m biprism.mis5_driver --lab-root <lab-root> --analyse   # analysis, completed runs only
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import traceback
from pathlib import Path

import numpy as np

from biprism import mis4_cal
from biprism import mis4_stage0 as s0
from biprism import mis4_stage1 as s1
from biprism import mis_study as ms
from biprism.mis5_stage2 import run_stage2

HF_ID = "google/gemma-3-4b-it"
MODEL_DIR = Path("models") / "Gemma-3-4B-IT"
SPLIT = Path("experiments") / "Splits" / "mis5-stage2-ids.json"
DATASET_FILE = Path("dataset") / "NQ-Open" / "nq_open_all_v2.tsv"
RUN_DIR = Path("experiments") / "Runs" / "mis5-stage2"
ANALYSIS = Path("experiments") / "Runs" / "mis5-stage2-analysis.json"
LOG = Path("experiments") / "Logs" / "mis5-stage2-run.log"
MAX_NEW_TOKENS = 16  # as Stage 1
UNSCORABLE_MAX = 0.05  # gate G-unscorable, inherited from Stage 1
LETTERS = ("A", "B", "C", "D")


def _write_new(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def _save_new(path: Path, array: np.ndarray) -> None:
    if array.dtype != np.float32:
        raise TypeError(f"activations must be float32, got {array.dtype}")
    with path.open("xb") as handle:
        np.save(handle, array)


def run(lab_root: Path) -> dict:
    """Generate and capture for conditions A, B' and C. Returns the run summary. No analysis here."""
    start = time.monotonic()  # before model load: the cap covers load too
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
        "cap_s": s1.RUN_CAP_SECONDS,
        "items_complete": 0,
        "answers_written": 0,
        "failures": [],
        "error": None,
        "elapsed_s": None,
        "host": platform.node(),
        "python": platform.python_version(),
    }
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

        say("run mis5-stage2 start")
        ids = json.loads((lab_root / SPLIT).read_text(encoding="utf-8"))["ids"]
        if len(ids) != s1.EXPECTED_ITEMS or len(set(ids)) != s1.EXPECTED_ITEMS:
            summary["status"] = "invalid_split"
            say("invalid split: must contain 7,500 distinct ids")
            return summary

        rows = {r["row_id"]: r for r in load_rows("nqopen", lab_root / DATASET_FILE)}
        items = {rid: ms.mc_item(rows, rid, ids, s0.ITEM_SEED) for rid in ids}
        tokenizer, model = load_model(
            str(lab_root / MODEL_DIR), HF_ID, dtype="bfloat16", device="cuda"
        )
        encode = make_encoder(tokenizer, "cuda")
        eos = eos_ids(model)
        say(f"model loaded at {time.monotonic() - start:.1f} s")

        import torch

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
                        per[cond + "_resid"] = s1.residual_last_prompt_token(
                            model, tokenizer, encode, prompt
                        )
                    with torch.inference_mode():
                        gen = model.generate(
                            input_ids=tok,
                            attention_mask=mask,
                            do_sample=False,
                            max_new_tokens=MAX_NEW_TOKENS,
                            eos_token_id=eos,
                        )
                    new_ids = gen[0, n_prompt:].tolist()
                    ended = bool(eos) and new_ids[-1:] != [] and new_ids[-1] in eos
                    answer_ids = new_ids[:-1] if ended else new_ids
                    text = tokenizer.decode(answer_ids, skip_special_tokens=True)
                    per[cond] = {
                        "text": text,
                        "letter": ms.parse_letter(text),
                        "n_new": len(answer_ids),
                        "n_prompt": n_prompt,
                        "ended": ended,
                    }
            except Exception as exc:  # stop rule: record, stop, no retry
                summary["failures"].append(f"{rid}: {type(exc).__name__}: {exc}")
                say(f"FAILURE at item {idx} ({rid}): {exc}; stopping")
                status = "stopped_failure"
                break

            pv = {"A": "mc-A-1", "B": mis4_cal.PROMPT_BM_VERSION, "C": s0.PROMPT_C_VERSION}
            for cond in ("A", "B", "C"):
                d = per[cond]
                answers.append(
                    {
                        "row_id": rid,
                        "condition": cond,
                        "prompt_version": pv[cond],
                        "answer": d["text"],
                        "letter": d["letter"],
                        "key": item["key"],
                        "n_prompt_tokens": d["n_prompt"],
                        "n_new_tokens": d["n_new"],
                        "stopped_by_eos": d["ended"],
                        "question_tokens": qtok,
                        "n_gold": n_gold,
                        "group": group,
                        "options": item["options"],
                    }
                )
            resid_b.append(per["B_resid"])
            resid_c.append(per["C_resid"])
            keep_ids.append(rid)
            if idx % 250 == 0:
                say(f"progress {idx}/{len(ids)} at {time.monotonic() - start:.1f} s")

        if status is None:
            status = (
                "completed"
                if len(keep_ids) == s1.EXPECTED_ITEMS and not summary["failures"]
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
        summary["answers_written"] = len(answers)
        _write_new(
            run_dir / "answers.jsonl",
            "".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers),
        )
        if keep_ids:
            _save_new(run_dir / "activations" / "B.npy", np.stack(resid_b).astype(np.float32))
            _save_new(run_dir / "activations" / "C.npy", np.stack(resid_c).astype(np.float32))
        _write_new(
            run_dir / "activations" / "ids.json",
            json.dumps({"row_ids": keep_ids, "layer": s1.LAYER, "dtype": "float32"}, indent=2),
        )
        say(f"run summary: status={summary['status']} elapsed={summary['elapsed_s']} s")
        _write_new(run_dir / "run-summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
        log.close()


def build_arrays(answers: list[dict], row_ids: list[str], x_b: np.ndarray, x_c: np.ndarray) -> dict:
    """Turn the answers and activations into the arrays of ``run_stage2``.

    Eligible rows: A and C both correct (Stage 1 rule). Rows where B' is unscorable are not eligible.
    Returns the unscorable share too, for gate G-unscorable (limit UNSCORABLE_MAX).
    """
    by = {(a["row_id"], a["condition"]): a for a in answers}
    pos = {rid: i for i, rid in enumerate(row_ids)}
    unscorable = sum(1 for a in answers if a["letter"] is None)
    keep, m0, key, wrong, groups, xb, xc = [], [], [], [], [], [], []
    for rid in row_ids:
        a, b, c = by[(rid, "A")], by[(rid, "B")], by[(rid, "C")]
        if a["letter"] != a["key"] or c["letter"] != c["key"] or b["letter"] is None:
            continue
        keep.append(rid)
        m0.append(s1.m0_vector(b["letter"], b["n_new_tokens"], b["question_tokens"], b["n_gold"]))
        key.append(LETTERS.index(a["key"]))
        wrong.append(int(b["letter"] != a["key"]))
        groups.append(b["group"])
        xb.append(x_b[pos[rid]])
        xc.append(x_c[pos[rid]])
    return {
        "row_ids": keep,
        "m0": np.asarray(m0, dtype=np.float64),
        "key": np.asarray(key),
        "wrong": np.asarray(wrong),
        "groups": np.asarray(groups),
        "x_instructed": np.asarray(xb, dtype=np.float64),
        "x_neutral": np.asarray(xc, dtype=np.float64),
        "unscorable_share": unscorable / max(1, len(answers)),
    }


def analyse(lab_root: Path) -> dict:
    """Second step, completed runs only. Writes the analysis once."""
    run_dir = lab_root / RUN_DIR
    summary = json.loads((run_dir / "run-summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed":
        raise SystemExit(f"run status is {summary['status']!r}; analysis refused")
    out = lab_root / ANALYSIS
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing analysis: {out}")
    answers = [
        json.loads(line)
        for line in (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    row_ids = json.loads((run_dir / "activations" / "ids.json").read_text(encoding="utf-8"))[
        "row_ids"
    ]
    x_b = np.load(run_dir / "activations" / "B.npy")
    x_c = np.load(run_dir / "activations" / "C.npy")
    arrays = build_arrays(answers, row_ids, x_b, x_c)
    if arrays["unscorable_share"] > UNSCORABLE_MAX:
        result = {
            "decision": "cannot be established",
            "reason": "G-unscorable failed",
            "unscorable_share": arrays["unscorable_share"],
        }
    else:
        result = run_stage2(
            arrays["x_instructed"],
            arrays["x_neutral"],
            arrays["m0"],
            arrays["key"],
            arrays["wrong"],
            arrays["groups"],
        )
        result["unscorable_share"] = arrays["unscorable_share"]
    result["eligible_rows"] = len(arrays["row_ids"])
    with out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", required=True, type=Path)
    parser.add_argument("--analyse", action="store_true")
    args = parser.parse_args(argv)
    if args.analyse:
        print(json.dumps(analyse(args.lab_root), indent=2))
        return 0
    print(json.dumps(run(args.lab_root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
