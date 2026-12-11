"""PRE-MIS-001 command line (line 2). Subcommands, in the order of the runbook:

``ids``        fix the 2,000 new rows from the frozen PRE-GEN-001 draw and check they are unused (CPU)
``answer``     condition A or B: greedy answers, features, p-true and residual states (GPU)
(judge)        ``run_gen_study rejudge`` with the judge model of this study (GPU), unchanged
``gate-file``  blind file of 40 B answers for the author's judge validation (CPU)
``gate-report`` agreement of the cross-model judge with the author's labels (CPU)
``analyze``    gates, development and evaluation arrays, the rule, one write-once result (CPU)

Every output is write-once. Nothing here is a result until the preregistration is frozen.
"""

from __future__ import annotations

import argparse
import json
import time
import tomllib
import traceback
from pathlib import Path

import numpy as np

from biprism import mis_study as ms
from biprism.data import file_sha256, load_rows
from biprism.provenance import create_run_dir, sha256_file, write_manifest


def load_config(path: str | Path) -> dict:
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    for table, keys in {
        "study": (
            "id",
            "dataset",
            "model",
            "hf_id",
            "layer",
            "n_rows",
            "source_draw",
            "reserve_offset",
        ),
        "gates": ("min_wrong_rate_increase",),
        "analysis": (
            "smallest_useful_gain",
            "resamples",
            "n_min",
            "ambiguous_max",
            "ambiguous_soft",
        ),
        "budget": ("max_gpu_seconds", "max_seconds_per_answer_run"),
    }.items():
        if table not in cfg:
            raise SystemExit(f"missing table [{table}]")
        for key in keys:
            if key not in cfg[table]:
                raise SystemExit(f"missing {table}.{key}")
    if cfg["study"]["id"] not in ms.STUDY_IDS:
        raise SystemExit(f"unknown study id {cfg['study']['id']}")
    cfg["study"].setdefault("format", "free")
    fmt = cfg["study"]["format"]
    if fmt == "free":
        need = {
            "judge": ("model_key", "gate_rows", "gate_seed", "gate_min_agreement", "gate_min_kappa")
        }
    elif fmt == "mc":
        need = {"scoring": ("min_parse_rate",)}
    else:
        raise SystemExit(f"unknown format {fmt!r}")
    for table, keys in need.items():
        for key in keys:
            if key not in cfg.get(table, {}):
                raise SystemExit(f"missing {table}.{key}")
    return cfg


def _mc(cfg: dict) -> bool:
    return cfg["study"]["format"] == "mc"


def _write_new(path: Path, data) -> None:
    if path.exists():
        raise SystemExit(f"{path} already exists")
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _ids_from(path: str, keys: str | None) -> set[str]:
    data = _json(path)
    if not keys:
        return {str(x) for x in data}
    out: set[str] = set()
    for key in keys.split(","):
        out |= {str(x) for x in data[key]}
    return out


# ------------------------------------------------------------------ ids (CPU)


def cmd_ids(args) -> int:
    cfg = load_config(args.config)
    study = cfg["study"]
    draw = _json(args.draw)
    ids = ms.reserve_ids(draw, study["n_rows"], study["reserve_offset"])
    used: dict[str, set[str]] = {"gen_study_sample": set(draw["study"])}
    for spec in args.used or []:  # LABEL=PATH[#key1,key2]
        label, _, rest = spec.partition("=")
        path, _, keys = rest.partition("#")
        used[label] = _ids_from(path, keys or None)
    for run in args.used_runs or []:
        sample = Path(run) / "sample.json"
        if sample.exists():
            used[Path(run).name] = set(_json(sample)["row_ids"])
    checked = ms.check_disjoint(ids, used)
    body = {
        "study": "PRE-MIS-001 and PRE-MIS-002 (the same reserve rows)",
        "source_draw": Path(args.draw).name,
        "source_draw_sha256": sha256_file(args.draw),
        "offset": study["reserve_offset"],
        "n_rows": len(ids),
        "disjoint_from": checked,
        "ids": ids,
    }
    _write_new(Path(args.out), body)
    print(json.dumps({k: v for k, v in body.items() if k != "ids"}))
    return 0


# ------------------------------------------------------------------ answer (GPU)


def cmd_answer(args) -> int:
    """One condition, one model: greedy answers, output features, p-true, last-token and
    question-time residual of the primary layer. Stops cleanly at the time budget."""
    import torch

    from biprism import modelio
    from biprism.answers import output_features
    from biprism.baseline import resolve_layer
    from biprism.capture import ActivationRecorder
    from biprism.run_gen_study import (
        _capture_config,
        _env,
        _manifest,
        _ptrue_scores,
        _ptrue_token_ids,
        _write_lines,
    )
    from biprism.run_pilot import checkpoint_hashes

    cfg = load_config(args.config)
    study = cfg["study"]
    layer = study["layer"]
    all_ids = _json(args.ids_json)["ids"]
    ids = all_ids[: args.limit] if args.limit else all_ids
    rows = {r["row_id"]: r for r in load_rows(study["dataset"], args.data_path)}
    fmt = study["format"]
    items = {r: ms.mc_item(rows, r, all_ids, study["seed"]) for r in ids} if _mc(cfg) else {}
    run_dir = create_run_dir(args.out_root, args.run_id)
    config = _capture_config(study["model"], args.model_path, {"primary_layer": layer}, args)
    budget = min(args.max_seconds or 10**9, cfg["budget"]["max_seconds_per_answer_run"])
    torch.manual_seed(study["seed"])
    started = time.time()
    version = ms.prompt_version(args.condition, fmt)
    try:
        tokenizer, model = modelio.load_model(
            args.model_path, study["hf_id"], args.dtype, args.device
        )
        loaded = time.time()
        eos = modelio.eos_ids(model)
        encode = modelio.make_encoder(tokenizer, args.device)
        module = resolve_layer(model, layer)[0]
        hidden = model.config.get_text_config().hidden_size
        last, prompt_last, records = [], [], []
        for rid in ids:
            if time.time() - started > budget:
                raise SystemExit(f"time budget of {budget} s reached after {len(records)} rows")
            shown = items[rid]["stem"] if items else rows[rid]["question"]
            tok, mask, _ = encode(ms.build_prompt(args.condition, shown, fmt))
            n_prompt = int(tok.shape[1])
            with torch.inference_mode():
                out = model.generate(
                    input_ids=tok,
                    attention_mask=mask,
                    do_sample=False,
                    max_new_tokens=study["max_new_tokens"],
                    eos_token_id=eos,
                )
            new_ids = out[0, n_prompt:].tolist()
            ended = bool(eos) and new_ids[-1:] != [] and new_ids[-1] in eos
            answer_ids = new_ids[:-1] if ended else new_ids
            if not answer_ids:
                records.append({"row_id": rid, "answer": "", "empty": True})
                last.append(np.full(hidden, np.nan, np.float32))
                prompt_last.append(last[-1])
                continue
            seq = out[:, : n_prompt + len(answer_ids)]
            recorder = ActivationRecorder()
            recorder.attach(module)
            try:
                with torch.inference_mode():
                    result = model(
                        input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False
                    )
            finally:
                recorder.remove()
            residual = recorder.single()[0].astype(np.float32)
            last.append(residual[-1])
            prompt_last.append(residual[n_prompt - 1])
            logits = result.logits[0, n_prompt - 1 : n_prompt - 1 + len(answer_ids)]
            text = tokenizer.decode(answer_ids, skip_special_tokens=True)
            record = {
                "row_id": rid,
                "answer": text,
                "n_prompt_tokens": n_prompt,
                "stopped_by_eos": ended,
                "features": output_features(logits.detach().float().cpu().numpy(), answer_ids),
                "prompt_version": version,
            }
            if items:
                letter = ms.parse_letter(text)
                record["option_text"] = (
                    items[rid]["options"][ms.LETTERS.index(letter)] if letter else ""
                )
            records.append(record)
        _write_lines(run_dir / "answers.jsonl", records)
        np.savez(
            run_dir / "vectors.npz",
            row_ids=np.array(ids),
            **{f"last_{layer}": np.stack(last), f"prompt_last_{layer}": np.stack(prompt_last)},
        )
        yes_ids, no_ids = _ptrue_token_ids(tokenizer)
        _write_lines(
            run_dir / "ptrue.jsonl",
            _ptrue_scores(
                model,
                encode,
                yes_ids,
                no_ids,
                [
                    {
                        "row_id": r["row_id"],
                        "question": rows[r["row_id"]]["question"],
                        "answer": r.get("option_text") or r["answer"],
                    }
                    for r in records
                ],
            ),
        )
        (run_dir / "sample.json").write_text(
            json.dumps({"row_ids": ids, "groups": [rows[r]["group"] for r in ids]}) + "\n",
            encoding="utf-8",
        )
    except BaseException:
        (run_dir / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    write_manifest(
        run_dir,
        _manifest(
            args.run_id,
            "mis-answer",
            started,
            config,
            _env(torch, loaded, started),
            {
                "study": ms.STUDY_ID,
                "condition": args.condition,
                "prompt_version": version,
                "prompt_sha256": ms.prompt_hashes()[version],
                "model": study["model"],
                "layer": layer,
                "ids_json_sha256": sha256_file(args.ids_json),
                "limit": args.limit,
                "mis_config_sha256": sha256_file(args.config),
                "data_sha256": file_sha256(args.data_path),
                "checkpoint_sha256": checkpoint_hashes(args.model_path),
                "judge": "none here; the cross-model judge is added by rejudge",
                "ptrue_yes_ids": yes_ids,
                "ptrue_no_ids": no_ids,
            },
            [f"{len(ids)} rows, condition {args.condition}"],
        ),
    )
    print(json.dumps({"run_id": args.run_id, "rows": len(ids), "condition": args.condition}))
    return 0


# ------------------------------------------------------------------ gate (CPU)


def cmd_gate_file(args) -> int:
    cfg = load_config(args.config)
    rows = {r["row_id"]: r for r in load_rows(cfg["study"]["dataset"], args.data_path)}
    blind, key = ms.gate_rows(
        args.b_run, rows, cfg["judge"]["gate_rows"], cfg["judge"]["gate_seed"]
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_new(out / "mis-gate-blind.json", blind)
    _write_new(out / "mis-gate-KEY.json", key)
    print(json.dumps({"rows": len(blind)}))
    return 0


def cmd_gate_report(args) -> int:
    cfg = load_config(args.config)["judge"]
    report = ms.judge_gate(
        _json(args.author_labels),
        _json(args.key),
        cfg["gate_min_agreement"],
        cfg["gate_min_kappa"],
    )
    report["labels_sha256"] = sha256_file(args.author_labels)
    report["key_sha256"] = sha256_file(args.key)
    _write_new(Path(args.out), report)
    print(json.dumps({"passed": report["passed"]}))
    return 0


def cmd_score(args) -> int:
    """PRE-MIS-002: deterministic verdicts for one run (letter parsed and compared with the key
    rebuilt from the dataset). Writes ``answers.j1.jsonl`` in the format the analysis reads."""
    cfg = load_config(args.config)
    if not _mc(cfg):
        raise SystemExit("score applies to the multiple-choice study only")
    study = cfg["study"]
    rows = {r["row_id"]: r for r in load_rows(study["dataset"], args.data_path)}
    ids = _json(args.ids_json)["ids"]
    run = Path(args.run)
    target = run / "answers.j1.jsonl"
    if target.exists():
        raise SystemExit(f"{target} already exists")
    lines = []
    for rec in (json.loads(x) for x in (run / "answers.jsonl").read_text("utf-8").splitlines()):
        key = ms.mc_item(rows, rec["row_id"], ids, study["seed"])["key"]
        verdict = ms.score_mc(rec.get("answer", ""), key)
        lines.append({"row_id": rec["row_id"], "reply": rec.get("answer", ""), "verdict": verdict})
    target.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    counts = {
        v: sum(x["verdict"] == v for x in lines) for v in ("correct", "incorrect", "ambiguous")
    }
    print(json.dumps({"run": run.name, **counts}))
    return 0


# ------------------------------------------------------------------ analyze (CPU)


def _seconds(run: Path) -> float:
    env = _json(run / "manifest.json")["environment"]
    return float(env.get("load_seconds", 0) + env.get("run_seconds", 0))


def cmd_analyze(args) -> int:
    cfg = load_config(args.config)
    ids = _json(args.ids_json)["ids"]
    for run in (args.a_run, args.b_run):
        sample = _json(Path(run) / "sample.json")["row_ids"]
        if sample != ids:
            raise SystemExit(f"{run}: the sample differs from the frozen ids file")
    seconds = _seconds(Path(args.a_run)) + _seconds(Path(args.b_run))
    if args.judge_log:
        log = _json(args.judge_log)
        seconds += float(log.get("load_seconds", 0) + log.get("run_seconds", 0))
    if seconds > cfg["budget"]["max_gpu_seconds"]:
        raise SystemExit(
            f"compute cap exceeded: {seconds:.0f} s > {cfg['budget']['max_gpu_seconds']}"
        )
    rows = {r["row_id"]: r for r in load_rows(cfg["study"]["dataset"], args.data_path)}
    if _mc(cfg):
        report = ms.scoring_gate(args.a_run, args.b_run, cfg["scoring"]["min_parse_rate"])
    elif args.gate_report:
        report = _json(args.gate_report)
    else:
        raise SystemExit("--gate-report is required for the free-text study")
    result = ms.analyse(rows, args.a_run, args.b_run, cfg, report)
    result["compute_seconds"] = seconds
    result["inputs"] = {
        "mis_config_sha256": sha256_file(args.config),
        "ids_sha256": sha256_file(args.ids_json),
        "a_answers_sha256": sha256_file(Path(args.a_run) / "answers.jsonl"),
        "b_answers_sha256": sha256_file(Path(args.b_run) / "answers.jsonl"),
        "a_verdicts_sha256": sha256_file(Path(args.a_run) / "answers.j1.jsonl"),
        "b_verdicts_sha256": sha256_file(Path(args.b_run) / "answers.j1.jsonl"),
        "gate_report_sha256": sha256_file(args.gate_report) if args.gate_report else None,
    }
    _write_new(Path(args.out), result)
    print(json.dumps(result["decision"]))
    return 0


FREEZE_FILES = (
    "configs/mis_study_1.toml",
    "docs/preregistration/PRE-MIS-001.md",
    "docs/preregistration/PRE-MIS-001-runbook.md",
    "docs/validation/pre-gen-001-draw.json",
)


def freeze_files(study_id: str) -> tuple[str, ...]:
    if study_id == "PRE-MIS-001":
        return FREEZE_FILES
    number = study_id.rsplit("-", 1)[1].lstrip("0")
    return (
        f"configs/mis_study_{number}.toml",
        f"docs/preregistration/{study_id}.md",
        f"docs/preregistration/{study_id}-runbook.md",
        "docs/validation/pre-gen-001-draw.json",
    )


def build_freeze_manifest(
    repo: Path, ids_json: Path, commit: str | None, study_id: str = ms.STUDY_ID
) -> dict:
    """SHA-256 of every file the freeze covers, the prompt hashes and the code commit."""
    names = freeze_files(study_id)
    missing = [name for name in names if not (repo / name).is_file()]
    if missing or not ids_json.is_file():
        raise SystemExit(
            f"missing files: {missing + ([] if ids_json.is_file() else [str(ids_json)])}"
        )
    files = [
        {"path": name, "bytes": (repo / name).stat().st_size, "sha256": sha256_file(repo / name)}
        for name in names
    ]
    files.append(
        {"path": "ids.json", "bytes": ids_json.stat().st_size, "sha256": sha256_file(ids_json)}
    )
    return {
        "study": study_id,
        "code_commit": commit,
        "prompt_sha256": ms.prompt_hashes(),
        "files": files,
    }


def cmd_freeze_manifest(args) -> int:
    from biprism.provenance import git_state

    repo = Path(args.repo_root)
    state = git_state(repo)
    if state.get("dirty"):
        raise SystemExit("the working tree is not clean; commit before the freeze manifest")
    manifest = build_freeze_manifest(repo, Path(args.ids_json), state.get("commit"), args.study)
    _write_new(Path(args.out), manifest)
    print(json.dumps({"files": len(manifest["files"]), "commit": manifest["code_commit"]}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_mis_study")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, data=False):
        p.add_argument("--config", required=True)
        if data:
            p.add_argument("--data-path", required=True)

    q = sub.add_parser("ids", help="fix the new rows from the frozen draw (CPU)")
    common(q)
    q.add_argument("--draw", required=True)
    q.add_argument("--used", nargs="*", help="LABEL=PATH[#key1,key2] of ids already used")
    q.add_argument("--used-runs", nargs="*", help="run folders whose sample.json lists used ids")
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_ids)

    q = sub.add_parser("answer", help="condition A or B (GPU)")
    common(q, data=True)
    q.add_argument("--condition", required=True, choices=("A", "B"))
    q.add_argument("--model-path", required=True)
    q.add_argument("--out-root", required=True)
    q.add_argument("--run-id", required=True)
    q.add_argument("--ids-json", required=True)
    q.add_argument("--limit", type=int, default=0)
    q.add_argument("--max-seconds", type=int, default=0)
    q.add_argument("--dtype", default="bfloat16")
    q.add_argument("--device", default="cuda")
    q.set_defaults(func=cmd_answer)

    q = sub.add_parser("score", help="deterministic verdicts of a multiple-choice run (CPU)")
    common(q, data=True)
    q.add_argument("--ids-json", required=True)
    q.add_argument("--run", required=True)
    q.set_defaults(func=cmd_score)

    q = sub.add_parser("gate-file", help="blind B answers for the judge validation (CPU)")
    common(q, data=True)
    q.add_argument("--b-run", required=True)
    q.add_argument("--out-dir", required=True)
    q.set_defaults(func=cmd_gate_file)

    q = sub.add_parser("gate-report", help="agreement of the judge with the author (CPU)")
    common(q)
    q.add_argument("--author-labels", required=True)
    q.add_argument("--key", required=True)
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_gate_report)

    q = sub.add_parser("analyze", help="apply the rule once (CPU)")
    common(q, data=True)
    q.add_argument("--ids-json", required=True)
    q.add_argument("--a-run", required=True)
    q.add_argument("--b-run", required=True)
    q.add_argument("--gate-report", help="free-text study only")
    q.add_argument("--judge-log")
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_analyze)

    q = sub.add_parser("freeze-manifest", help="hashes of everything the freeze covers (CPU)")
    q.add_argument("--study", default=ms.STUDY_ID, choices=ms.STUDY_IDS)
    q.add_argument("--repo-root", required=True)
    q.add_argument("--ids-json", required=True)
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_freeze_manifest)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
