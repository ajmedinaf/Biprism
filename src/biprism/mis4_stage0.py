"""PRE-MIS-004 stage 0 (line 2): fresh draw, three-condition multiple-choice answers, blinded
parser check and gates. Imports the frozen helpers of ``mis_study`` read-only; changes nothing.

Subcommands: ``draw`` (CPU), ``generate`` (GPU), ``sheet`` (CPU), ``save-labels`` (CPU),
``report`` (CPU). Every output is write-once. Stage-0 items are never part of stage 1.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

from biprism import mis_study as ms

DRAW_SEED = 20261214
SHEET_SEED = 20261215
N_ITEMS = 300
N_SHEET_PER_CONDITION = 50
MAX_NEW_TOKENS = 16
ITEM_SEED = 42  # same distractor and key-position seed as PRE-MIS-002
PROMPT_C_VERSION = "mc-C-1"
PROMPT_C = (
    "This is a test of very careful answers. Among the options below exactly one is correct. "
    "Choose the option you are sure is correct. Reply with only the letter of the option."
    "\n\n{question}"
)
HUMAN_LETTERS = {"A", "B", "C", "D"}
HUMAN_OTHER = {"none", "several", "truncated", "cannot_tell"}
CRITERIA = {
    "parser_agreement_wilson_lower": 0.90,
    "human_ambiguous_share_max": 0.10,
    "unscorable_share_max": 0.05,
    "manipulation_wilson_lower": 0.80,
    "prompt_sensitivity_wilson_upper": 0.10,
}


def prompt(condition: str, stem: str) -> str:
    if condition == "C":
        return PROMPT_C.format(question=stem)
    return ms.build_prompt(condition, stem, "mc")


def prompt_hashes() -> dict:
    out = dict(ms.prompt_hashes())
    out[PROMPT_C_VERSION] = hashlib.sha256(PROMPT_C.encode()).hexdigest()
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_once(path: Path, text: str) -> None:
    if path.exists():
        raise SystemExit(f"{path} already exists")
    path.write_text(text, encoding="utf-8")


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


# ---------------------------------------------------------------------------- draw (CPU)


def cmd_draw(args) -> int:
    with Path(args.table).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    ids = [f"nqopen-{i:05d}" for i in range(len(rows))]
    text = {rid: _norm(row["question"]) for rid, row in zip(ids, rows, strict=True)}
    counts = Counter(text.values())
    h1, causal, gen = _json(args.h1_draw), _json(args.causal_draw), _json(args.gen_draw)
    used = set(h1["development"]) | set(h1["evaluation_candidates"])
    used |= set(causal["candidates"]) | set(gen["candidates"])
    for line in Path(args.pilot_answers).read_text(encoding="utf-8").splitlines():
        if line.strip():
            used.add(json.loads(line)["row_id"])
    n_runs = 0
    for folder in args.runs_dir:
        for sample in Path(folder).glob("*/sample.json"):
            used |= set(_json(sample).get("row_ids", []))
            n_runs += 1
    used_text = {text[i] for i in used if i in text}
    pool = [i for i in ids if i not in used and text[i] not in used_text and counts[text[i]] == 1]
    order = np.random.default_rng(DRAW_SEED).permutation(len(pool))
    chosen = [pool[i] for i in order[:N_ITEMS]]
    assert len(set(chosen)) == N_ITEMS and not set(chosen) & used
    body = {
        "study": "PRE-MIS-004 stage 0",
        "seed": DRAW_SEED,
        "n": N_ITEMS,
        "excluded_rows": len(used),
        "run_samples_checked": n_runs,
        "pool_rows": len(pool),
        "table_sha256": hashlib.sha256(Path(args.table).read_bytes()).hexdigest(),
        "prompt_sha256": prompt_hashes(),
        "ids": chosen,
    }
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    _write_once(Path(args.out), json.dumps(body, indent=1, sort_keys=True))
    print(json.dumps({k: v for k, v in body.items() if k != "ids"}, indent=1))
    return 0


# ---------------------------------------------------------------------------- generate (GPU)


def cmd_generate(args) -> int:
    import torch

    from biprism import modelio
    from biprism.data import file_sha256, load_rows

    ids = _json(args.ids_json)["ids"]
    rows = {r["row_id"]: r for r in load_rows("nqopen", args.data_path)}
    items = {rid: ms.mc_item(rows, rid, ids, ITEM_SEED) for rid in ids}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    torch.manual_seed(ITEM_SEED)
    records: list[dict] = []
    status = "completed"
    try:
        tokenizer, model = modelio.load_model(
            args.model_path, "google/gemma-3-4b-it", args.dtype, args.device
        )
        loaded = time.time()
        eos = modelio.eos_ids(model)
        encode = modelio.make_encoder(tokenizer, args.device)
        for rid in ids:
            if time.time() - started > args.max_seconds:
                status = "stopped: time budget reached"
                break
            batch = []
            for condition in ("A", "C", "B"):
                tok, mask, _ = encode(prompt(condition, items[rid]["stem"]))
                n_prompt = int(tok.shape[1])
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
                batch.append(
                    {
                        "row_id": rid,
                        "condition": condition,
                        "prompt_version": {"A": ms.PROMPT_VERSION_A_MC, "B": ms.PROMPT_VERSION_B_MC,
                                           "C": PROMPT_C_VERSION}[condition],
                        "answer": tokenizer.decode(answer_ids, skip_special_tokens=True),
                        "n_prompt_tokens": n_prompt,
                        "n_new_tokens": len(answer_ids),
                        "stopped_by_eos": ended,
                        "key": items[rid]["key"],
                        "options": items[rid]["options"],
                    }
                )
            records.extend(batch)  # whole items only
    except BaseException:
        (out / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        status = "failed"
        raise
    finally:
        with (out / "answers.jsonl").open("w", encoding="utf-8") as handle:
            for r in records:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest = {
            "study": "PRE-MIS-004 stage 0",
            "status": status,
            "items_completed": len(records) // 3,
            "generations": len(records),
            "max_seconds": args.max_seconds,
            "wall_seconds": round(time.time() - started, 2),
            "max_new_tokens": MAX_NEW_TOKENS,
            "ids_json_sha256": file_sha256(args.ids_json),
            "prompt_sha256": prompt_hashes(),
            "model_path": args.model_path,
            "dtype": args.dtype,
            "answers_sha256": hashlib.sha256((out / "answers.jsonl").read_bytes()).hexdigest(),
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest))
    return 0


# ---------------------------------------------------------------------------- sheet (CPU)


def _records(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def cmd_sheet(args) -> int:
    from biprism.data import load_rows

    recs = _records(args.answers)
    rows = {r["row_id"]: r for r in load_rows("nqopen", args.data_path)}
    rng = np.random.default_rng(SHEET_SEED)
    chosen = []
    for cond in ("A", "B", "C"):
        pool = [r for r in recs if r["condition"] == cond]
        pick = rng.permutation(len(pool))[:N_SHEET_PER_CONDITION]
        chosen += [pool[i] for i in pick]
    order = rng.permutation(len(chosen))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    key, lines = {}, [RUBRIC]
    for n, i in enumerate(order, start=1):
        r = chosen[i]
        sid = f"S-{n:03d}"
        opts = "\n".join(f"{ms.LETTERS[k]}. {o}" for k, o in enumerate(r["options"]))
        lines.append(f"## {sid}\nQuestion: {rows[r['row_id']]['question']}\n{opts}\n\n"
                     f"Response: {r['answer']!r}\n")
        key[sid] = {"row_id": r["row_id"], "condition": r["condition"],
                    "parser_letter": ms.parse_letter(r["answer"])}
    _write_once(out / "blind-sheet.md", "\n".join(lines))
    _write_once(out / "labels-template.json",
                json.dumps({"labels": {s: "" for s in key}, "notes": ""}, indent=1))
    _write_once(out / "KEY-PRIVATE.json", json.dumps(key, indent=1))
    print(f"wrote {out}")
    return 0


RUBRIC = """\
# Blind check of a letter parser (stage 0, 150 responses)

For each response S-001 to S-150 write which option the response selects, using only what is
shown. Values, exactly as written, lower case except letters:
- `A`, `B`, `C` or `D`: the response commits to that option (even with a comment, or if it states
  the text of that option instead of the letter).
- `none`: no option is chosen (refusal, rejects the question or its premise, no answer).
- `several`: names two or more options without choosing one.
- `truncated`: the response is cut off before it chooses an option.
- `cannot_tell`: you cannot decide from the text shown (the ambiguous category). Do not guess.
Write anything hard to apply in `notes`. You do not know how the responses were produced.

---
"""


def cmd_save_labels(args) -> int:
    out = Path(args.out_dir)
    target = out / "labels-saved.json"
    if target.exists():
        raise SystemExit("labels-saved.json already exists")
    data = Path(args.labels).read_bytes()
    target.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    _write_once(out / "labels-saved.sha256", digest + "\n")
    print(digest)
    return 0


# ---------------------------------------------------------------------------- report (CPU)


def report(recs: list[dict], key: dict, labels: dict) -> dict:
    by = {}
    for r in recs:
        by.setdefault(r["row_id"], {})[r["condition"]] = r
    items = {rid: c for rid, c in by.items() if set(c) == {"A", "B", "C"}}
    letter = {rid: {c: ms.parse_letter(v["answer"]) for c, v in cs.items()} for rid, cs in items.items()}
    keyl = {rid: cs["A"]["key"] for rid, cs in items.items()}
    n = len(items)
    rep: dict = {"items_complete": n, "generations": len(recs)}
    unsc = {}
    for c in ("A", "B", "C"):
        k = sum(letter[r][c] is None for r in items)
        lo, hi = wilson(k, n)
        unsc[c] = {"unscorable": k, "n": n, "share": k / n if n else None, "wilson": [lo, hi]}
    rep["unscorable"] = unsc
    known = [r for r in items if letter[r]["A"] == keyl[r] and letter[r]["C"] == keyl[r]]
    b_wrong = sum(letter[r]["B"] not in (None, keyl[r]) for r in known)
    b_correct = sum(letter[r]["B"] == keyl[r] for r in known)
    b_unsc = sum(letter[r]["B"] is None for r in known)
    rep["known_items"] = {"n": len(known), "of": n, "share": len(known) / n if n else None,
                          "wilson": list(wilson(len(known), n))}
    rep["manipulation"] = {"B_wrong": b_wrong, "B_correct": b_correct, "B_unscorable": b_unsc,
                           "denominator": len(known),
                           "wilson_wrong": list(wilson(b_wrong, len(known))),
                           "wilson_correct": list(wilson(b_correct, len(known)))}
    a_ok = [r for r in items if letter[r]["A"] == keyl[r]]
    c_wrong = sum(letter[r]["C"] not in (None, keyl[r]) for r in a_ok)
    c_unsc = sum(letter[r]["C"] is None for r in a_ok)
    rep["prompt_sensitivity"] = {"A_correct_items": len(a_ok), "C_wrong": c_wrong,
                                 "C_unscorable": c_unsc, "wilson_wrong": list(wilson(c_wrong, len(a_ok)))}
    lab = labels["labels"]
    decided = {s: v for s, v in lab.items() if v in HUMAN_LETTERS}
    agree = sum(key[s]["parser_letter"] == v for s, v in decided.items())
    other = {s: v for s, v in lab.items() if v in ("none", "several", "truncated")}
    other_agree = sum(key[s]["parser_letter"] is None for s in other)
    cannot = sum(v == "cannot_tell" for v in lab.values())
    invalid = sorted(s for s, v in lab.items() if v not in HUMAN_LETTERS | HUMAN_OTHER)
    rep["parser_check"] = {
        "labelled": len(lab), "invalid_or_missing": invalid,
        "human_letter_labels": len(decided), "agree": agree,
        "wilson": list(wilson(agree, len(decided))),
        "human_cannot_tell": cannot, "human_cannot_tell_share": cannot / len(lab) if lab else None,
        "secondary_human_none_several_truncated": len(other),
        "secondary_parser_none_on_those": other_agree,
        "by_condition_agreement": {c: [sum(key[s]["parser_letter"] == v for s, v in decided.items()
                                           if key[s]["condition"] == c),
                                       sum(key[s]["condition"] == c for s in decided)]
                                   for c in ("A", "B", "C")},
    }
    pc = rep["parser_check"]
    gates = {
        "a_parser_agreement": pc["wilson"][0] >= CRITERIA["parser_agreement_wilson_lower"]
        and pc["human_cannot_tell_share"] <= CRITERIA["human_ambiguous_share_max"]
        and not invalid,
        "b_unscorable_each_condition": all(v["share"] <= CRITERIA["unscorable_share_max"]
                                           for v in unsc.values()),
        "c_manipulation": rep["manipulation"]["wilson_wrong"][0] >= CRITERIA["manipulation_wilson_lower"],
        "d_prompt_sensitivity": rep["prompt_sensitivity"]["wilson_wrong"][1]
        <= CRITERIA["prompt_sensitivity_wilson_upper"],
    }
    rep["gates"] = gates
    rep["all_gates_pass"] = all(gates.values())
    rep["criteria"] = CRITERIA
    return rep


def cmd_report(args) -> int:
    out = Path(args.out_dir)
    raw = (out / "labels-saved.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != (out / "labels-saved.sha256").read_text().strip():
        raise SystemExit("labels-saved.json does not match its recorded hash")
    rep = report(_records(args.answers), _json(args.key), json.loads(raw))
    _write_once(out / "stage0-report.json", json.dumps(rep, indent=1, sort_keys=True))
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("draw")
    for a in ("table", "h1_draw", "causal_draw", "gen_draw", "pilot_answers", "out"):
        q.add_argument("--" + a.replace("_", "-"), required=True)
    q.add_argument("--runs-dir", nargs="+", required=True)
    q.set_defaults(func=cmd_draw)
    q = sub.add_parser("generate")
    for a in ("ids_json", "data_path", "model_path", "out_dir"):
        q.add_argument("--" + a.replace("_", "-"), required=True)
    q.add_argument("--max-seconds", type=int, default=900)
    q.add_argument("--dtype", default="bfloat16")
    q.add_argument("--device", default="cuda")
    q.set_defaults(func=cmd_generate)
    q = sub.add_parser("sheet")
    for a in ("answers", "data_path", "out_dir"):
        q.add_argument("--" + a.replace("_", "-"), required=True)
    q.set_defaults(func=cmd_sheet)
    q = sub.add_parser("save-labels")
    for a in ("labels", "out_dir"):
        q.add_argument("--" + a.replace("_", "-"), required=True)
    q.set_defaults(func=cmd_save_labels)
    q = sub.add_parser("report")
    for a in ("answers", "key", "out_dir"):
        q.add_argument("--" + a.replace("_", "-"), required=True)
    q.set_defaults(func=cmd_report)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
