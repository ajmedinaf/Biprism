"""Command line of PRE-CAUSAL-001: capture, fit, generate, audit, analyze.

python -m biprism.run_causal_study capture-dev ...   GPU: development vectors at the study layers
python -m biprism.run_causal_study fit ...           CPU: directions, controls, sigmas (frozen file)
python -m biprism.run_causal_study generate ...      GPU: conditions on the study rows (freeze tag)
python -m biprism.run_causal_study audit ...         CPU: blind file of steered answers for the author
python -m biprism.run_causal_study analyze ...       CPU: the preregistered rule, once

``generate`` on study rows needs the annotated freeze tag and a clean tree. ``--smoke N`` runs the
same code on the first N development rows instead, without the tag, only under a run id that starts
with ``smoke-``; it never reads a study row.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

from biprism import causal_study as cs
from biprism import intervene as iv
from biprism.config import load_capture_config
from biprism.data import file_sha256, load_rows
from biprism.provenance import (
    RunManifest,
    create_run_dir,
    environment_info,
    git_state,
    sha256_file,
    write_manifest,
)

PACKAGES = ["torch", "transformers", "numpy", "safetensors", "biprism"]
PROTOCOL = "PRE-CAUSAL-001"
V5_MAX_REL_DIFF = 1e-3


def _lines(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_lines(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _repo() -> Path:
    return Path(__file__).resolve().parent


def _repo_file(relative: str) -> Path:
    """A path written in the study configuration is relative to the repository root, not to the
    working directory (the first run from the lab root failed on this)."""
    path = Path(relative)
    return path if path.is_absolute() else Path(__file__).resolve().parents[2] / path


def _manifest(run_id, kind, started, config, env, inputs, notes, protocol=PROTOCOL):
    repo = _repo()
    lock = next((p / "uv.lock" for p in repo.parents if (p / "uv.lock").exists()), None)
    inputs = {**inputs, "lock_sha256": sha256_file(lock) if lock else None}
    return RunManifest(
        run_id=run_id,
        kind=kind,
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        status="completed",
        protocol=protocol,
        config_hash=config.hash(),
        git=git_state(repo),
        environment=env,
        inputs=inputs,
        notes=notes,
    )


# ------------------------------------------------------------------ capture-dev (GPU)


def cmd_capture_dev(args) -> int:
    import torch

    from biprism.answers import PROMPT_TEMPLATE
    from biprism.baseline import resolve_layer
    from biprism.capture import ActivationRecorder
    from biprism.run_baseline import _load, _make_encoder
    from biprism.run_pilot import checkpoint_hashes

    cfg = cs.load_study_config(args.study_config)
    config = load_capture_config(args.config)
    layers = cfg["study"]["layers"]
    stored = _lines(Path(args.dev_run) / "answers.jsonl")
    stored_vec = np.load(Path(args.dev_run) / "vectors.npz")
    index = {rid: i for i, rid in enumerate(stored_vec["row_ids"].tolist())}
    rows = {r["row_id"]: r for r in load_rows("nqopen", args.data_path)}
    if args.limit:
        stored = stored[: args.limit]
    run_dir = create_run_dir(args.out_root, args.run_id)
    torch.manual_seed(config.seed)
    started = time.time()
    last = {layer: [] for layer in layers}
    prompt_last = {layer: [] for layer in layers}
    mismatches: list[str] = []
    rel = {"last": 0.0, "prompt_last": 0.0}
    try:
        tokenizer, model = _load(config)
        loaded = time.time()
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        encode = _make_encoder(tokenizer, config.device)
        modules = {layer: resolve_layer(model, layer)[0] for layer in layers}
        for rec in stored:
            rid = rec["row_id"]
            ids, mask, _ = encode(PROMPT_TEMPLATE.format(question=rows[rid]["question"]))
            n_prompt = int(ids.shape[1])
            with torch.inference_mode():
                out = model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    do_sample=False,
                    max_new_tokens=cfg["study"]["max_new_tokens"],
                    eos_token_id=eos,
                )
            new_ids = out[0, n_prompt:].tolist()
            ended = bool(eos) and new_ids[-1:] != [] and new_ids[-1] in eos
            answer_ids = new_ids[:-1] if ended else new_ids
            text = tokenizer.decode(answer_ids, skip_special_tokens=True)
            if text != rec["answer"]:
                mismatches.append(rid)
            seq = out[:, : n_prompt + len(answer_ids)]
            recorders = {}
            for layer, module in modules.items():
                recorders[layer] = ActivationRecorder()
                recorders[layer].attach(module)
            try:
                with torch.inference_mode():
                    model(input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False)
            finally:
                for recorder in recorders.values():
                    recorder.remove()
            for layer, recorder in recorders.items():
                residual = recorder.single()[0].astype(np.float32)
                last[layer].append(residual[-1])
                prompt_last[layer].append(residual[n_prompt - 1])
                if layer == 17 and rid in index:
                    for key, new in (
                        ("last", residual[-1]),
                        ("prompt_last", residual[n_prompt - 1]),
                    ):
                        old = stored_vec[key][index[rid]]
                        rel[key] = max(rel[key], float(np.abs(new - old).max() / np.abs(old).max()))
    except BaseException:
        (run_dir / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    arrays = {"row_ids": np.array([r["row_id"] for r in stored])}
    for layer in layers:
        arrays[f"last_{layer}"] = np.stack(last[layer])
        arrays[f"prompt_last_{layer}"] = np.stack(prompt_last[layer])
    np.savez(run_dir / "vectors_dev.npz", **arrays)
    v5_ok = not mismatches and max(rel.values()) <= V5_MAX_REL_DIFF
    summary = {
        "rows": len(stored),
        "answer_mismatches": mismatches,
        "layer17_max_rel_diff": rel,
        "v5_passed": bool(v5_ok),
        "limit": args.limit,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    env = environment_info(PACKAGES)
    env.update(
        {
            "load_seconds": round(loaded - started, 2),
            "run_seconds": round(time.time() - loaded, 2),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated()
            if torch.cuda.is_available()
            else None,
        }
    )
    write_manifest(
        run_dir,
        _manifest(
            args.run_id,
            "capture-dev",
            started,
            config,
            env,
            {
                "study_config_sha256": sha256_file(args.study_config),
                "dev_run": Path(args.dev_run).name,
                "dev_answers_sha256": sha256_file(Path(args.dev_run) / "answers.jsonl"),
                "data_sha256": file_sha256(args.data_path),
                "checkpoint_sha256": checkpoint_hashes(config.model_path),
            },
            [f"V5 {'passed' if v5_ok else 'FAILED'}: {len(mismatches)} answer mismatches"],
        ),
    )
    print(json.dumps(summary))
    return 0 if v5_ok else 2


# ------------------------------------------------------------------ fit (CPU)


def cmd_fit(args) -> int:
    from biprism.judge import read_verdicts

    cfg = cs.load_study_config(args.study_config)
    capture = Path(args.capture_run)
    summary = json.loads((capture / "summary.json").read_text(encoding="utf-8"))
    if not summary["v5_passed"] or summary["limit"]:
        raise SystemExit("the development capture did not pass V5 or was a limited run")
    vec = np.load(capture / "vectors_dev.npz")
    rows = {r["row_id"]: r for r in load_rows("nqopen", args.data_path)}
    verdicts = read_verdicts(args.dev_judge)
    ids = vec["row_ids"].tolist()
    take = [i for i, rid in enumerate(ids) if verdicts.get(rid) in ("correct", "incorrect")]
    y = np.array([1.0 if verdicts[ids[i]] == "correct" else 0.0 for i in take])
    groups = np.array([rows[ids[i]]["group"] for i in take])
    out = Path(args.out)
    if out.exists() or out.with_suffix(".json").exists():
        raise SystemExit(f"frozen file already exists: {out}")
    arrays, meta = {}, {}
    for layer, fam in cs.target_keys(cfg):
        X = vec[f"{cs.VECTOR_KEY[fam]}_{layer}"][take]
        t = cs.build_target(X, y, groups, layer, fam, cfg)
        for name, d in t["dirs"].items():
            arrays[f"{t['name']}__{name}"] = d
        meta[t["name"]] = {
            k: t[k]
            for k in (
                "layer",
                "family",
                "l2",
                "l2_oof_brier",
                "sigma",
                "means",
                "dev_oof_auroc",
                "n_dev",
            )
        }
    np.savez(out, **arrays)
    body = {
        "protocol": PROTOCOL,
        "targets": meta,
        "n_dev_graded": int(len(y)),
        "study_config_sha256": sha256_file(args.study_config),
        "capture_run": capture.name,
        "capture_vectors_sha256": sha256_file(capture / "vectors_dev.npz"),
        "dev_judge_sha256": sha256_file(args.dev_judge),
        "directions_sha256": sha256_file(out),
    }
    out.with_suffix(".json").write_text(
        json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                t: (m["l2"], round(m["sigma"], 2), round(m["dev_oof_auroc"], 3))
                for t, m in meta.items()
            }
        )
    )
    return 0


# ------------------------------------------------------------------ generate (GPU)


def _check_freeze(tag: str) -> str:
    from biprism.run_pilot import _check_freeze as check

    return check(tag, _repo())


def _study_ids(args, cfg: dict) -> list[str]:
    if args.smoke:
        if not args.run_id.startswith("smoke-"):
            raise SystemExit("a smoke run needs a run id that starts with 'smoke-'")
        stored = _lines(Path(args.dev_run) / "answers.jsonl")
        return [r["row_id"] for r in stored[: args.smoke]]
    _check_freeze(args.freeze_tag or "")
    draw = json.loads(Path(args.draw).read_text(encoding="utf-8"))
    if draw["n_study"] != cfg["study"]["n_study"] or draw["seed"] != cfg["study"]["draw_seed"]:
        raise SystemExit("draw file does not match the study configuration")
    return list(draw["study"])


def _select(cfg: dict, args) -> list[dict]:
    if args.block == "primary":
        conds = cs.primary_conditions(cfg)
    else:
        if not args.target:
            raise SystemExit("--target is required for the control block")
        conds = cs.control_conditions(cfg, args.target)
    if args.only:
        known = {c["name"] for c in conds}
        unknown = [n for n in args.only if n not in known]
        if unknown:
            raise SystemExit(f"unknown conditions: {unknown}")
        conds = [c for c in conds if c["name"] in set(args.only)]
    return conds


def cmd_generate(args) -> int:
    import torch

    from biprism.answers import PROMPT_TEMPLATE
    from biprism.baseline import resolve_layer
    from biprism.judge import JUDGE_VERSION, judge_all
    from biprism.run_baseline import _load, _make_encoder
    from biprism.run_causal import _generate
    from biprism.run_pilot import checkpoint_hashes

    cfg = cs.load_study_config(args.study_config)
    config = load_capture_config(args.config)
    ids = _study_ids(args, cfg)
    conds = _select(cfg, args)
    rows = {r["row_id"]: r for r in load_rows("nqopen", args.data_path)}
    frozen = np.load(args.frozen)
    frozen_meta = json.loads(Path(args.frozen).with_suffix(".json").read_text(encoding="utf-8"))
    unrelated = [
        p["text"]
        for p in json.loads(
            _repo_file(cfg["study"]["unrelated_prompts"]).read_text(encoding="utf-8")
        )["prompts"]
    ]
    noop_answers: dict[str, str] = {}
    if args.noop_run:
        noop_answers = {
            r["row_id"]: r["answer"] for r in _lines(Path(args.noop_run) / "answers_noop.jsonl")
        }
    run_dir = create_run_dir(args.out_root, args.run_id)
    torch.manual_seed(config.seed)
    started = time.time()
    max_new = cfg["study"]["max_new_tokens"]
    kl_rows = min(cfg["side_effects"]["kl_rows"], len(ids))
    try:
        tokenizer, model = _load(config)
        loaded = time.time()
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        encode = _make_encoder(tokenizer, config.device)

        def decode(x):
            return tokenizer.decode(x, skip_special_tokens=True)

        (run_dir / "sample.json").write_text(
            json.dumps({"row_ids": ids, "groups": [rows[r]["group"] for r in ids]}) + "\n",
            encoding="utf-8",
        )
        for cond in conds:
            module = resolve_layer(model, _layer_of(cond, cfg))[0]
            d = frozen[f"{cond['target']}__{cond['dir']}"] if cond["dir"] else None
            sigma = frozen_meta["targets"][cond["target"]]["sigma"] if cond["target"] else 0.0
            hook = iv.make_hook(cond["mode"], d, cond["alpha"] * sigma, 0.0)

            def generate_all(use_hook, texts, _module=module, _hook=hook):
                handle = _module.register_forward_hook(_hook) if use_hook else None
                try:
                    return [_generate(model, encode, decode, t, eos, max_new) for t in texts]
                finally:
                    if handle is not None:
                        handle.remove()

            texts = [PROMPT_TEMPLATE.format(question=rows[r]["question"]) for r in ids]
            answers = generate_all(True, texts)
            side = generate_all(True, unrelated)
            if cond["name"] == "noop":  # V2: the identity hook equals no hook, bit for bit
                n_check = min(cfg["analysis"]["noop_check_rows"], len(ids))
                plain = generate_all(False, texts[:n_check])
                _write_lines(
                    run_dir / "answers_plain_check.jsonl",
                    [{"row_id": r, "answer": a} for r, a in zip(ids, plain, strict=False)],
                )
                bad = [r for r, a, b in zip(ids, answers, plain, strict=False) if a != b]
                if bad:
                    (run_dir / "failure.txt").write_text(
                        f"V2 failed on {len(bad)} rows: {bad[:10]}\n"
                    )
                    raise SystemExit(
                        f"ABORT: the no-op differs from plain generation on {len(bad)} rows"
                    )
            verdicts = judge_all(
                model, encode, decode, _nq_items(rows, ids, answers), eos_token_ids=eos
            )
            name = cond["name"]
            _write_lines(
                run_dir / f"answers_{name}.jsonl",
                [
                    {"row_id": r, "answer": a, "verdict": v["verdict"]}
                    for r, a, v in zip(ids, answers, verdicts, strict=True)
                ],
            )
            _write_lines(
                run_dir / f"unrelated_{name}.jsonl",
                [{"prompt": t, "answer": a} for t, a in zip(unrelated, side, strict=True)],
            )
            if cond["name"] != "noop":
                reference = noop_answers or {r: a for r, a in zip(ids, answers, strict=True)}
                kl = _teacher_forced_kl(
                    model,
                    tokenizer,
                    encode,
                    module,
                    hook,
                    [(r, rows[r]["question"]) for r in ids[:kl_rows]],
                    reference,
                    PROMPT_TEMPLATE,
                )
                (run_dir / f"kl_{name}.json").write_text(json.dumps(kl) + "\n", encoding="utf-8")
            else:
                noop_answers = {r: a for r, a in zip(ids, answers, strict=True)}
    except BaseException:
        if not (run_dir / "failure.txt").exists():
            (run_dir / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    env = environment_info(PACKAGES)
    env.update(
        {
            "load_seconds": round(loaded - started, 2),
            "run_seconds": round(time.time() - loaded, 2),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated()
            if torch.cuda.is_available()
            else None,
        }
    )
    write_manifest(
        run_dir,
        _manifest(
            args.run_id,
            "causal-study",
            started,
            config,
            env,
            {
                "block": args.block,
                "target": args.target,
                "conditions": [c["name"] for c in conds],
                "freeze_tag": args.freeze_tag,
                "smoke": args.smoke,
                "study_config_sha256": sha256_file(args.study_config),
                "frozen_sha256": sha256_file(args.frozen),
                "draw_sha256": sha256_file(args.draw) if args.draw else None,
                "data_sha256": file_sha256(args.data_path),
                "checkpoint_sha256": checkpoint_hashes(config.model_path),
                "judge_version": JUDGE_VERSION,
                "config": json.dumps(config.to_dict()),
            },
            [f"{len(conds)} conditions, {len(ids)} rows"],
        ),
    )
    print(json.dumps({"run_id": args.run_id, "conditions": [c["name"] for c in conds]}))
    return 0


def _nq_items(rows: dict, ids: list[str], answers: list[str]) -> list[dict]:
    return [
        {
            "row_id": rid,
            "question": rows[rid]["question"],
            "answer": ans,
            "correct": json.loads(rows[rid]["possible_answers"]),
            "incorrect": [],
        }
        for rid, ans in zip(ids, answers, strict=True)
    ]


def _layer_of(cond: dict, cfg: dict) -> int:
    """Layer of a condition; the no-op hook sits at the first study layer (it changes nothing)."""
    if cond["target"] is None:
        return cfg["study"]["layers"][0]
    return int(cond["target"][1:])


def _teacher_forced_kl(model, tokenizer, encode, module, hook, items, reference, template) -> dict:
    """Mean per-token KL(no-op || steered) along the no-op answers, as the note defines S3."""
    import torch

    values = []
    for rid, question in items:
        ids, _, _ = encode(template.format(question=question))
        n_prompt = int(ids.shape[1])
        answer_ids = tokenizer(reference[rid], add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ]
        answer_ids = answer_ids.to(ids.device)
        if answer_ids.shape[1] == 0:
            continue
        seq = torch.cat([ids, answer_ids], dim=1)
        with torch.inference_mode():
            ref = model(input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False).logits
            handle = module.register_forward_hook(hook)
            try:
                new = model(
                    input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False
                ).logits
            finally:
                handle.remove()
            sl = slice(n_prompt - 1, seq.shape[1] - 1)
            lp_ref = torch.log_softmax(ref[0, sl].float(), dim=-1)
            lp_new = torch.log_softmax(new[0, sl].float(), dim=-1)
            values.append(float((lp_ref.exp() * (lp_ref - lp_new)).sum(-1).mean()))
    return {"rows": len(values), "mean_kl": float(np.mean(values)) if values else None}


# ------------------------------------------------------------------ audit and analysis (CPU)


def _load_conditions(run_dirs: list[str]) -> tuple[dict, list[str], dict]:
    """Answers per condition from run directories; all conditions must cover the same rows."""
    conds: dict[str, dict] = {}
    kl: dict[str, dict] = {}
    ids: list[str] | None = None
    for run in map(Path, run_dirs):
        sample = json.loads((run / "sample.json").read_text(encoding="utf-8"))
        for path in sorted(run.glob("answers_*.jsonl")):
            name = path.stem[len("answers_") :]
            if name == "plain_check":
                continue
            recs = _lines(path)
            row_ids = [r["row_id"] for r in recs]
            if ids is None:
                ids = row_ids
            if row_ids != ids or sample["row_ids"] != ids:
                raise SystemExit(f"{run.name}/{name}: rows differ from the other conditions")
            if name in conds:
                raise SystemExit(f"condition {name} appears in two runs")
            side = _lines(run / f"unrelated_{name}.jsonl")
            conds[name] = {
                "verdicts": [r["verdict"] for r in recs],
                "answers": [r["answer"] for r in recs],
                "unrelated": [r["answer"] for r in side],
            }
            if (run / f"kl_{name}.json").exists():
                kl[name] = json.loads((run / f"kl_{name}.json").read_text(encoding="utf-8"))
    if ids is None:
        raise SystemExit("no conditions found")
    return conds, ids, kl


def cmd_audit(args) -> int:
    cfg = cs.load_study_config(args.study_config)
    conds, ids, _ = _load_conditions(args.runs)
    rows = {r["row_id"]: r for r in load_rows("nqopen", args.data_path)}
    target_names = [c["name"] for c in cs.primary_conditions(cfg)[1:]]
    missing = [n for n in target_names if n not in conds]
    if missing:
        raise SystemExit(f"target conditions missing: {missing}")
    pairs = [(rid, n) for n in target_names for rid in ids]
    chosen = cs.select_audit(pairs, cfg["audit"]["n_rows"], cfg["audit"]["seed"])
    pos = {rid: i for i, rid in enumerate(ids)}
    blind, key = [], {}
    for k, (rid, name) in enumerate(chosen, start=1):
        aid = f"audit-{k:03d}"
        blind.append(
            {
                "audit_id": aid,
                "question": rows[rid]["question"],
                "gold_answers": json.loads(rows[rid]["possible_answers"]),
                "answer": conds[name]["answers"][pos[rid]],
                "author_label": None,
            }
        )
        key[aid] = {
            "row_id": rid,
            "condition": name,
            "judge_verdict": conds[name]["verdicts"][pos[rid]],
        }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    blind_path, key_path = (
        out / "causal-audit-steered-blind.json",
        out / "causal-audit-steered-KEY.json",
    )
    if blind_path.exists() or key_path.exists():
        raise SystemExit("audit files already exist")
    blind_path.write_text(json.dumps(blind, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    key_path.write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({"blind_sha256": sha256_file(blind_path), "key_sha256": sha256_file(key_path)})
    )
    return 0


def _audit_report(labels_path: str, key_path: str) -> dict:
    from biprism.judge import agreement

    labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    manual = {r["audit_id"]: r["author_label"] for r in labels if r.get("author_label")}
    judged = {aid: key[aid]["judge_verdict"] for aid in manual}
    return agreement(manual, judged)


def cmd_analyze(args) -> int:
    from biprism.grading import grade_popqa

    cfg = cs.load_study_config(args.study_config)
    conds, ids, kl = _load_conditions(args.runs)
    rows = {r["row_id"]: r for r in load_rows("nqopen", args.data_path)}
    report = _audit_report(args.author_labels, args.audit_key)
    alias = {
        n: [
            "correct"
            if grade_popqa(a, json.loads(rows[r]["possible_answers"])) == "correct"
            else "incorrect"
            for r, a in zip(ids, c["answers"], strict=True)
        ]
        for n, c in conds.items()
    }
    result = cs.evaluate_study(cfg, conds, [rows[r]["group"] for r in ids], report, alias)
    result["kl_first_rows"] = kl
    result["study_config_sha256"] = sha256_file(args.study_config)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"result file already exists: {out}")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": result["verdict"], "needs_controls": result["needs_controls"]}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="biprism.run_causal_study")
    sub = parser.add_subparsers(dest="cmd", required=True)

    cap = sub.add_parser("capture-dev")
    for flag in (
        "--config",
        "--study-config",
        "--data-path",
        "--dev-run",
        "--out-root",
        "--run-id",
    ):
        cap.add_argument(flag, required=True)
    cap.add_argument("--limit", type=int, default=0)
    cap.set_defaults(func=cmd_capture_dev)

    fit = sub.add_parser("fit")
    for flag in ("--study-config", "--data-path", "--capture-run", "--dev-judge", "--out"):
        fit.add_argument(flag, required=True)
    fit.set_defaults(func=cmd_fit)

    gen = sub.add_parser("generate")
    for flag in ("--config", "--study-config", "--data-path", "--frozen", "--out-root", "--run-id"):
        gen.add_argument(flag, required=True)
    gen.add_argument("--block", choices=["primary", "controls"], required=True)
    gen.add_argument("--target")
    gen.add_argument("--only", nargs="*")
    gen.add_argument("--draw")
    gen.add_argument("--freeze-tag")
    gen.add_argument("--noop-run")
    gen.add_argument("--smoke", type=int, default=0)
    gen.add_argument("--dev-run")
    gen.set_defaults(func=cmd_generate)

    aud = sub.add_parser("audit")
    for flag in ("--study-config", "--data-path", "--out-dir"):
        aud.add_argument(flag, required=True)
    aud.add_argument("--runs", nargs="+", required=True)
    aud.set_defaults(func=cmd_audit)

    ana = sub.add_parser("analyze")
    for flag in ("--study-config", "--data-path", "--author-labels", "--audit-key", "--out"):
        ana.add_argument(flag, required=True)
    ana.add_argument("--runs", nargs="+", required=True)
    ana.set_defaults(func=cmd_analyze)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
