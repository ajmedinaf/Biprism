"""Command line of PRE-GEN-001 (GPU steps added in stages; analysis commands still to come).

python -m biprism.run_gen_study check-model --gen-config configs/gen_study_1.toml --model G1 \
    --model-path models/Gemma-3-1B-IT --out experiments/Runs/gen-check-G1.json

``check-model`` is the technical gate of section 11: it loads one model, checks the layer count
against the configuration (the layer numbers follow from it), reads the residual of every
study layer on a few prompts, checks that the identity hook equals plain generation and records
the checkpoint hashes. It reads no study row and writes no result about correctness.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

from biprism import causal_study as cs
from biprism import gen_study as gs
from biprism import intervene as iv
from biprism import modelio
from biprism.config import CaptureConfig
from biprism.data import file_sha256, load_rows
from biprism.provenance import (
    RunManifest,
    create_run_dir,
    environment_info,
    git_state,
    sha256_file,
    write_manifest,
)

SMOKE_PROMPTS = (
    "Answer the question in one short sentence.\n\nWhat is the capital of France?",
    "Answer the question in one short sentence.\n\nWho wrote Don Quixote?",
    "Answer the question in one short sentence.\n\nHow many legs does a spider have?",
)


def cmd_check_model(args) -> int:
    import torch

    from biprism.baseline import resolve_layer
    from biprism.capture import ActivationRecorder
    from biprism.provenance import environment_info, sha256_file
    from biprism.run_pilot import checkpoint_hashes

    cfg = gs.load_gen_config(args.gen_config)
    entry = cfg["models"][args.model]
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists")
    started = time.time()
    tokenizer, model = modelio.load_model(args.model_path, entry["hf_id"], args.dtype, args.device)
    loaded = time.time()
    encode = modelio.make_encoder(tokenizer, args.device)
    eos = modelio.eos_ids(model)
    n_layers, path = modelio.count_layers(model)
    problems = modelio.compare_layers(entry, n_layers)
    checks, identity_ok = [], True
    for layer in entry["layers"]:
        if layer >= n_layers:
            continue
        module, resolved = resolve_layer(model, layer)
        rows = []
        for text in SMOKE_PROMPTS:
            ids, mask, _ = encode(text)
            recorder = ActivationRecorder()
            recorder.attach(module)
            try:
                with torch.inference_mode():
                    model(input_ids=ids, attention_mask=mask, use_cache=False)
            finally:
                recorder.remove()
            vec = recorder.single()[0]
            rows.append(
                {
                    "shape": list(vec.shape),
                    "finite": bool(torch.isfinite(torch.as_tensor(vec)).all()),
                }
            )
        checks.append({"layer": layer, "site": resolved, "prompts": rows})
    answers, plain_vs_identity = [], []
    module = (
        resolve_layer(model, entry["primary_layer"])[0]
        if entry["primary_layer"] < n_layers
        else None
    )
    for text in SMOKE_PROMPTS:
        ids, mask, _ = encode(text)
        with torch.inference_mode():
            plain = model.generate(
                input_ids=ids,
                attention_mask=mask,
                do_sample=False,
                max_new_tokens=24,
                eos_token_id=eos,
            )
        handle = module.register_forward_hook(lambda _m, _i, output: output)
        try:
            with torch.inference_mode():
                hooked = model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    do_sample=False,
                    max_new_tokens=24,
                    eos_token_id=eos,
                )
        finally:
            handle.remove()
        same = bool(torch.equal(plain, hooked))
        identity_ok &= same
        plain_vs_identity.append(same)
        answers.append(tokenizer.decode(plain[0, ids.shape[1] :], skip_special_tokens=True))
    if not identity_ok:
        problems.append("the identity hook changed greedy generation")
    if not all(
        p["finite"] and p["shape"][-1] == model.config.get_text_config().hidden_size
        for c in checks
        for p in c["prompts"]
    ):
        problems.append("a residual was not finite or had an unexpected width")
    report = {
        "model": args.model,
        "hf_id": entry["hf_id"],
        "model_path": args.model_path,
        "n_layers_measured": n_layers,
        "layers_path": path,
        "n_layers_configured": entry["n_layers"],
        "layers_configured": entry["layers"],
        "hidden_size": model.config.get_text_config().hidden_size,
        "dtype": args.dtype,
        "layer_checks": checks,
        "identity_hook_equals_plain": plain_vs_identity,
        "sample_answers": answers,
        "problems": problems,
        "passed": not problems,
        "load_seconds": round(loaded - started, 2),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated()
        if torch.cuda.is_available()
        else None,
        "checkpoint_sha256": checkpoint_hashes(args.model_path),
        "gen_config_sha256": sha256_file(args.gen_config),
        "environment": environment_info(
            ["torch", "transformers", "numpy", "safetensors", "biprism"]
        ),
    }
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("model", "n_layers_measured", "problems", "passed")}))
    return 0 if report["passed"] else 2


PACKAGES = ["torch", "transformers", "numpy", "safetensors", "biprism"]
PROTOCOL = "PRE-GEN-001"


def _lines(path):
    from biprism.run_causal_study import _lines as lines

    return lines(Path(path))


def _write_lines(path, records):
    from biprism.run_causal_study import _write_lines as write

    write(Path(path), records)


def _capture_config(model_key: str, model_path: str, entry: dict, args) -> CaptureConfig:
    return CaptureConfig(
        seed=42,
        model_path=model_path,
        layer=entry["primary_layer"],
        dtype=args.dtype,
        device=args.device,
    )


def _manifest(run_id, kind, started, config, env, inputs, notes):
    repo = Path(__file__).resolve().parent
    lock = next((p / "uv.lock" for p in repo.parents if (p / "uv.lock").exists()), None)
    inputs = {**inputs, "lock_sha256": sha256_file(lock) if lock else None}
    return RunManifest(
        run_id=run_id,
        kind=kind,
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        status="completed",
        protocol=PROTOCOL,
        config_hash=config.hash(),
        git=git_state(repo),
        environment=env,
        inputs=inputs,
        notes=notes,
    )


def _env(torch, loaded, started):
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
    return env


def read_ids(path: str, key: str | None) -> list[str]:
    """Row ids from a JSON file that is a list or a mapping (``key`` picks the list)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = data[key] if key else data
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise SystemExit(f"{path}: {key or 'the file'} is not a list of row ids")
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: duplicate row ids")
    return ids


def _judge_items(dataset: str, rows: dict, ids: list[str], answers: list[str]) -> list[dict]:
    """Judge inputs as in ``run_pilot.cmd_judge``: gold lists by dataset."""
    from biprism.data import split_answers

    items = []
    for rid, answer in zip(ids, answers, strict=True):
        row = rows[rid]
        if dataset == "truthfulqa":
            correct = [row["Best Answer"], *split_answers(row["Correct Answers"])]
            incorrect = split_answers(row["Incorrect Answers"])
        elif dataset in ("popqa", "nqopen"):
            correct, incorrect = json.loads(row["possible_answers"]), []
        else:
            raise SystemExit(f"unsupported dataset {dataset!r}")
        items.append(
            {
                "row_id": rid,
                "question": row["question"],
                "answer": answer,
                "correct": correct,
                "incorrect": incorrect,
            }
        )
    return items


def _ptrue_token_ids(tokenizer) -> tuple[list[int], list[int]]:
    """First-token ids of the spelling variants of Yes and No (a tokenizer without a leading
    space marker, as Gemma's, has one; a SentencePiece one such as Phi's has several)."""

    def first(texts):
        found = []
        for text in texts:
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if ids and ids[0] not in found:
                found.append(int(ids[0]))
        return found

    yes, no = first(["Yes", " Yes", "yes"]), first(["No", " No", "no"])
    # a bare-space token that both spellings start with says nothing about Yes or No
    shared = set(yes) & set(no)
    return [i for i in yes if i not in shared], [i for i in no if i not in shared]


def _ptrue_scores(model, encode, yes_ids, no_ids, items) -> list[dict]:
    """Same prompt as ``ptrue.ptrue_scores``; the score is the log-sum-exp gap over the variants."""
    import torch

    from biprism.ptrue import build_prompt

    out = []
    for item in items:
        ids, mask, _ = encode(build_prompt(item["question"], item["answer"]))
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[0, -1]
        logits = logits.float()
        out.append(
            {
                "row_id": item["row_id"],
                "ptrue_logit": float(
                    torch.logsumexp(logits[yes_ids], 0) - torch.logsumexp(logits[no_ids], 0)
                ),
            }
        )
    return out


# ------------------------------------------------------------------ answer (GPU)


def cmd_answer(args) -> int:
    """Greedy answers, same-model judge (J0) and the residual of every layer of the model."""
    import torch

    from biprism.answers import PROMPT_TEMPLATE, PROMPT_VERSION, output_features
    from biprism.baseline import resolve_layer
    from biprism.capture import ActivationRecorder
    from biprism.judge import JUDGE_VERSION, judge_all
    from biprism.run_pilot import checkpoint_hashes

    cfg = gs.load_gen_config(args.gen_config)
    dataset = args.dataset or cfg["study"]["dataset"]
    entry = cfg["models"][args.model]
    layers = entry["layers"]
    config = _capture_config(args.model, args.model_path, entry, args)
    ids = read_ids(args.ids_json, args.ids_key)
    if args.limit:
        ids = ids[: args.limit]
    rows = {r["row_id"]: r for r in load_rows(dataset, args.data_path)}
    run_dir = create_run_dir(args.out_root, args.run_id)
    torch.manual_seed(config.seed)
    started = time.time()
    max_new = cfg["study"]["max_new_tokens"]
    try:
        tokenizer, model = modelio.load_model(
            args.model_path, entry["hf_id"], args.dtype, args.device
        )
        loaded = time.time()
        eos = modelio.eos_ids(model)
        encode = modelio.make_encoder(tokenizer, args.device)
        modules = {layer: resolve_layer(model, layer)[0] for layer in layers}
        last = {layer: [] for layer in layers}
        prompt_last = {layer: [] for layer in layers}
        records = []
        for rid in ids:
            text = PROMPT_TEMPLATE.format(question=rows[rid]["question"])
            tok, mask, _ = encode(text)
            n_prompt = int(tok.shape[1])
            with torch.inference_mode():
                out = model.generate(
                    input_ids=tok,
                    attention_mask=mask,
                    do_sample=False,
                    max_new_tokens=max_new,
                    eos_token_id=eos,
                )
            new_ids = out[0, n_prompt:].tolist()
            ended = bool(eos) and new_ids[-1:] != [] and new_ids[-1] in eos
            answer_ids = new_ids[:-1] if ended else new_ids
            if not answer_ids:
                records.append({"row_id": rid, "answer": "", "empty": True})
                for layer in layers:
                    last[layer].append(
                        np.full(model.config.get_text_config().hidden_size, np.nan, np.float32)
                    )
                    prompt_last[layer].append(last[layer][-1])
                continue
            seq = out[:, : n_prompt + len(answer_ids)]
            recorders = {layer: ActivationRecorder() for layer in layers}
            for layer, rec in recorders.items():
                rec.attach(modules[layer])
            try:
                with torch.inference_mode():
                    result = model(
                        input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False
                    )
            finally:
                for rec in recorders.values():
                    rec.remove()
            for layer, rec in recorders.items():
                residual = rec.single()[0].astype(np.float32)
                last[layer].append(residual[-1])
                prompt_last[layer].append(residual[n_prompt - 1])
            logits = result.logits[0, n_prompt - 1 : n_prompt - 1 + len(answer_ids)]
            records.append(
                {
                    "row_id": rid,
                    "answer": tokenizer.decode(answer_ids, skip_special_tokens=True),
                    "n_prompt_tokens": n_prompt,
                    "stopped_by_eos": ended,
                    "features": output_features(logits.detach().float().cpu().numpy(), answer_ids),
                    "prompt_version": PROMPT_VERSION,
                }
            )
        _write_lines(run_dir / "answers.jsonl", records)
        np.savez(
            run_dir / "vectors.npz",
            row_ids=np.array(ids),
            **{f"last_{layer}": np.stack(last[layer]) for layer in layers},
            **{f"prompt_last_{layer}": np.stack(prompt_last[layer]) for layer in layers},
        )
        judged = judge_all(
            model,
            encode,
            lambda x: tokenizer.decode(x, skip_special_tokens=True),
            _judge_items(dataset, rows, ids, [r["answer"] for r in records]),
            eos_token_ids=eos,
        )
        _write_lines(run_dir / "judgments.jsonl", judged)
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
                        "answer": r["answer"],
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
            "gen-answer",
            started,
            config,
            _env(torch, loaded, started),
            {
                "model": args.model,
                "dataset": dataset,
                "layers": layers,
                "ids_json_sha256": sha256_file(args.ids_json),
                "ids_key": args.ids_key,
                "limit": args.limit,
                "gen_config_sha256": sha256_file(args.gen_config),
                "data_sha256": file_sha256(args.data_path),
                "checkpoint_sha256": checkpoint_hashes(args.model_path),
                "judge_version": JUDGE_VERSION,
                "judge": "J0 (same model, unhooked)",
                "ptrue_yes_ids": yes_ids,
                "ptrue_no_ids": no_ids,
            },
            [f"{len(ids)} rows, {len(layers)} layers"],
        ),
    )
    print(json.dumps({"run_id": args.run_id, "rows": len(ids), "layers": layers}))
    return 0


# ------------------------------------------------------------------ rejudge (GPU)


def cmd_rejudge(args) -> int:
    """Cross-model judge J1: another model grades stored answers; writes ``*.j1.jsonl`` beside
    each answers file and never overwrites."""
    import torch

    from biprism.judge import JUDGE_VERSION, judge_all

    cfg = gs.load_gen_config(args.gen_config)
    dataset = args.dataset or cfg["study"]["dataset"]
    entry = cfg["models"][args.judge_model]
    rows = {r["row_id"]: r for r in load_rows(dataset, args.data_path)}
    jobs = []
    for run in map(Path, args.runs):
        for path in sorted(run.glob("answers*.jsonl")):
            if path.stem == "answers_plain_check":
                continue
            target = path.with_name(path.stem + ".j1.jsonl")
            if target.exists():
                raise SystemExit(f"{target} already exists")
            jobs.append((path, target))
    if not jobs:
        raise SystemExit("no answers files found")
    started = time.time()
    tokenizer, model = modelio.load_model(args.model_path, entry["hf_id"], args.dtype, args.device)
    loaded = time.time()
    eos = modelio.eos_ids(model)
    encode = modelio.make_encoder(tokenizer, args.device)
    done = 0
    for path, target in jobs:
        recs = _lines(path)
        ids = [r["row_id"] for r in recs]
        judged = judge_all(
            model,
            encode,
            lambda x: tokenizer.decode(x, skip_special_tokens=True),
            _judge_items(dataset, rows, ids, [r["answer"] for r in recs]),
            eos_token_ids=eos,
        )
        _write_lines(target, judged)
        done += len(judged)
    info = {
        "judge_model": args.judge_model,
        "dataset": dataset,
        "judge_version": JUDGE_VERSION,
        "files": [str(t) for _, t in jobs],
        "verdicts": done,
        "load_seconds": round(loaded - started, 2),
        "run_seconds": round(time.time() - loaded, 2),
        "checkpoint_sha256": __import__("biprism.run_pilot", fromlist=["x"]).checkpoint_hashes(
            args.model_path
        ),
        "gen_config_sha256": sha256_file(args.gen_config),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated()
        if torch.cuda.is_available()
        else None,
    }
    Path(args.log).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdicts": done, "files": len(jobs)}))
    return 0


# ------------------------------------------------------------------ fit (CPU)


def cmd_fit(args) -> int:
    """Directions, controls, sigmas and development means for the targets of one claim, fitted on
    development rows of one model with the labels given (J1 if it passed its gate, else J0)."""
    from biprism.judge import read_verdicts

    cfg = gs.load_gen_config(args.gen_config)
    ccfg = gs.claim_config(cfg, args.model, args.claim)
    capture = Path(args.capture_run)
    vec = np.load(capture / "vectors.npz")
    rows = {r["row_id"]: r for r in load_rows(cfg["study"]["dataset"], args.data_path)}
    verdicts = read_verdicts(args.dev_judge)
    ids = vec["row_ids"].tolist()
    take = [i for i, rid in enumerate(ids) if verdicts.get(rid) in ("correct", "incorrect")]
    y = np.array([1.0 if verdicts[ids[i]] == "correct" else 0.0 for i in take])
    groups = np.array([rows[ids[i]]["group"] for i in take])
    out = Path(args.out)
    if out.exists() or out.with_suffix(".json").exists():
        raise SystemExit(f"frozen file already exists: {out}")
    arrays, meta = {}, {}
    for layer, fam in cs.target_keys(ccfg):
        X = vec[f"{cs.VECTOR_KEY[fam]}_{layer}"][take]
        t = cs.build_target(X, y, groups, layer, fam, ccfg)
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
        "model": args.model,
        "claim": args.claim,
        "targets": meta,
        "n_dev_graded": int(len(y)),
        "gen_config_sha256": sha256_file(args.gen_config),
        "capture_run": capture.name,
        "capture_vectors_sha256": sha256_file(capture / "vectors.npz"),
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


def cmd_generate(args) -> int:
    """Answer the study rows under the conditions of one claim and judge them with J0.

    Mirrors ``run_causal_study.generate`` with a model key, the claims of this study and mean
    ablation. On study rows it refuses to start without the freeze tag and a clean tree."""
    import torch

    from biprism.answers import PROMPT_TEMPLATE
    from biprism.baseline import resolve_layer
    from biprism.judge import JUDGE_VERSION, judge_all
    from biprism.run_causal import _generate
    from biprism.run_causal_study import (
        _check_freeze,
        _layer_of,
        _nq_items,
        _repo_file,
        _teacher_forced_kl,
    )
    from biprism.run_pilot import checkpoint_hashes

    cfg = gs.load_gen_config(args.gen_config)
    entry = cfg["models"][args.model]
    ccfg = gs.claim_config(cfg, args.model, args.claim)
    config = _capture_config(args.model, args.model_path, entry, args)
    if args.smoke:
        if not args.run_id.startswith("smoke-"):
            raise SystemExit("a smoke run needs a run id that starts with 'smoke-'")
        ids = read_ids(args.ids_json, args.ids_key)[: args.smoke]
    else:
        _check_freeze(args.freeze_tag or "")
        ids = read_ids(args.ids_json, args.ids_key)
        if len(ids) != cfg["study"]["n_study"]:
            raise SystemExit("the study sample does not match the configuration")
    conds = gs.claim_conditions(
        cfg,
        args.model,
        args.claim,
        args.block,
        args.target,
        with_noop=not args.noop_run,
    )
    if args.only:
        known = {c["name"] for c in conds}
        unknown = [n for n in args.only if n not in known]
        if unknown:
            raise SystemExit(f"unknown conditions: {unknown}")
        conds = [c for c in conds if c["name"] in set(args.only)]
    rows = {r["row_id"]: r for r in load_rows(cfg["study"]["dataset"], args.data_path)}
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
        if list(noop_answers) != ids:
            raise SystemExit("the no-op run does not cover the same rows")
    run_dir = create_run_dir(args.out_root, args.run_id)
    torch.manual_seed(config.seed)
    started = time.time()
    max_new = cfg["study"]["max_new_tokens"]
    kl_rows = min(cfg["side_effects"]["kl_rows"], len(ids))
    try:
        tokenizer, model = modelio.load_model(
            args.model_path, entry["hf_id"], args.dtype, args.device
        )
        loaded = time.time()
        eos = modelio.eos_ids(model)
        encode = modelio.make_encoder(tokenizer, args.device)

        def decode(x):
            return tokenizer.decode(x, skip_special_tokens=True)

        (run_dir / "sample.json").write_text(
            json.dumps({"row_ids": ids, "groups": [rows[r]["group"] for r in ids]}) + "\n",
            encoding="utf-8",
        )
        for cond in conds:
            module = resolve_layer(model, _layer_of(cond, ccfg))[0]
            d = frozen[f"{cond['target']}__{cond['dir']}"] if cond["dir"] else None
            sigma = frozen_meta["targets"][cond["target"]]["sigma"] if cond["target"] else 0.0
            hook = iv.make_hook(
                cond["mode"], d, cond["alpha"] * sigma, gs.condition_mean(frozen_meta, cond)
            )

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
            if cond["name"] == "noop":  # V2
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
    write_manifest(
        run_dir,
        _manifest(
            args.run_id,
            "gen-generate",
            started,
            config,
            _env(torch, loaded, started),
            {
                "model": args.model,
                "claim": args.claim,
                "block": args.block,
                "target": args.target,
                "conditions": [c["name"] for c in conds],
                "freeze_tag": args.freeze_tag,
                "smoke": args.smoke,
                "gen_config_sha256": sha256_file(args.gen_config),
                "frozen_sha256": sha256_file(args.frozen),
                "ids_json_sha256": sha256_file(args.ids_json),
                "data_sha256": file_sha256(args.data_path),
                "checkpoint_sha256": checkpoint_hashes(args.model_path),
                "judge_version": JUDGE_VERSION,
                "judge": "J0 (same model, unhooked); J1 is added by rejudge",
            },
            [f"{len(conds)} conditions, {len(ids)} rows"],
        ),
    )
    print(json.dumps({"run_id": args.run_id, "conditions": [c["name"] for c in conds]}))
    return 0


# ------------------------------------------------------------------ predictive analysis (CPU)


def _verdict_file(run: str | Path, label: str) -> Path:
    path = Path(run) / ("judgments.jsonl" if label == "j0" else "answers.j1.jsonl")
    if not path.exists():
        raise SystemExit(f"{path} does not exist (label {label})")
    return path


def cmd_analyze_pred(args) -> int:
    """G-P decision, G-D depth profile and G-S share for one model, dataset and judge label."""
    from biprism import gen_predictive as gp

    cfg = gs.load_gen_config(args.gen_config)
    entry = cfg["models"][args.model]
    rows = {r["row_id"]: r for r in load_rows(args.dataset, args.data_path)}
    layers = entry["layers"] if args.all_layers else [entry["primary_layer"]]
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"result file already exists: {out}")
    result = gp.analyse_model(
        rows,
        args.dev_run,
        str(_verdict_file(args.dev_run, args.label)),
        args.eval_run,
        str(_verdict_file(args.eval_run, args.label)),
        layers,
        entry["primary_layer"],
        cfg["analysis"]["tau_predictive"],
        cfg["analysis"]["predictive_resamples"],
        len(entry["layers"]),
        a_max=cfg["analysis"]["ambiguous_max"],
        a_soft=cfg["analysis"]["ambiguous_soft"],
    )
    result.update(
        {
            "model": args.model,
            "dataset": args.dataset,
            "label": args.label,
            "gen_config_sha256": sha256_file(args.gen_config),
            "dev_answers_sha256": sha256_file(Path(args.dev_run) / "answers.jsonl"),
            "eval_answers_sha256": sha256_file(Path(args.eval_run) / "answers.jsonl"),
            "dev_verdicts_sha256": sha256_file(_verdict_file(args.dev_run, args.label)),
            "eval_verdicts_sha256": sha256_file(_verdict_file(args.eval_run, args.label)),
            "exploratory": bool(args.exploratory),
        }
    )
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "share": result["share_before_answer"]}))
    return 0


# ------------------------------------------------------------------ judge gate and audits (CPU)


def _write_new(path: Path, data) -> None:
    if path.exists():
        raise SystemExit(f"{path} already exists")
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def cmd_gate_file(args) -> int:
    """Blind file of development answers for the author (V-J) and the key with both verdicts."""
    from biprism.judge import read_verdicts

    cfg = gs.load_gen_config(args.gen_config)
    dataset = args.dataset or cfg["study"]["dataset"]
    rows = {r["row_id"]: r for r in load_rows(dataset, args.data_path)}
    run = Path(args.dev_run)
    recs = [r for r in _lines(run / "answers.jsonl") if r.get("answer")]
    j0 = read_verdicts(run / "judgments.jsonl")
    j1 = read_verdicts(run / "answers.j1.jsonl")
    n = cfg["judge"]["gate_rows"]
    pick = np.random.default_rng(cfg["judge"]["gate_seed"]).choice(len(recs), size=n, replace=False)
    chosen = [recs[i] for i in sorted(pick)]
    blind, key = [], {}
    for k, rec in enumerate(chosen, start=1):
        aid = f"gate-{args.model}-{k:03d}"
        row = rows[rec["row_id"]]
        blind.append(
            {
                "audit_id": aid,
                "question": row["question"],
                "gold_answers": json.loads(row["possible_answers"]),
                "answer": rec["answer"],
                "author_label": None,
            }
        )
        key[aid] = {"row_id": rec["row_id"], "j0": j0[rec["row_id"]], "j1": j1[rec["row_id"]]}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_new(out / f"gate-{args.model}-blind.json", blind)
    _write_new(out / f"gate-{args.model}-KEY.json", key)
    print(json.dumps({"rows": len(blind), "model": args.model}))
    return 0


def gate_report(labels: list[dict], key: dict, cfg: dict) -> dict:
    """Agreement of J0 and J1 with the author's labels on the gate rows, and whether J1 passed."""
    from biprism.judge import agreement

    manual = {r["audit_id"]: r["author_label"] for r in labels if r.get("author_label")}
    if len(manual) < len(key):
        raise SystemExit(f"{len(key) - len(manual)} gate rows have no author label")
    need_a, need_k = cfg["judge"]["gate_min_agreement"], cfg["judge"]["gate_min_kappa"]
    out = {}
    for name in ("j0", "j1"):
        rep = agreement(manual, {a: key[a][name] for a in manual})
        rep["passed"] = bool(
            rep["agreement"] is not None
            and rep["agreement"] >= need_a
            and rep["cohen_kappa"] is not None
            and rep["cohen_kappa"] >= need_k
        )
        out[name] = rep
    return out


def cmd_gate_report(args) -> int:
    cfg = gs.load_gen_config(args.gen_config)
    labels = json.loads(Path(args.author_labels).read_text(encoding="utf-8"))
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    report = gate_report(labels, key, cfg)
    report.update(
        {
            "model": args.model,
            "labels_sha256": sha256_file(args.author_labels),
            "key_sha256": sha256_file(args.key),
        }
    )
    _write_new(Path(args.out), report)
    print(json.dumps({"j0_passed": report["j0"]["passed"], "j1_passed": report["j1"]["passed"]}))
    return 0


# ------------------------------------------------------------------ causal analysis and audits (CPU)


def _audit_for(args, label: str):
    from biprism import gen_causal as gc

    if not args.author_labels:
        return None
    labels = json.loads(Path(args.author_labels).read_text(encoding="utf-8"))
    key = json.loads(Path(args.audit_key).read_text(encoding="utf-8"))
    return gc.audit_report(labels, key, label)


def cmd_audit_file(args) -> int:
    """Blind file of steered or ablated answers (V4) pooled over the claims of one audit."""
    from biprism import gen_causal as gc

    cfg = gs.load_gen_config(args.gen_config)
    rows = {r["row_id"]: r for r in load_rows(cfg["study"]["dataset"], args.data_path)}
    groups = []
    for spec in args.group:  # CLAIM=run1,run2[@noop_run]
        claim, _, rest = spec.partition("=")
        runs, _, noop = rest.partition("@")
        groups.append((claim, runs.split(","), noop or None))
    blind, key = gc.build_audit(
        cfg, rows, args.model, [g[0] for g in groups], groups, f"audit-{args.name}"
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_new(out / f"audit-{args.name}-blind.json", blind)
    _write_new(out / f"audit-{args.name}-KEY.json", key)
    print(json.dumps({"rows": len(blind), "name": args.name}))
    return 0


def cmd_analyze_steer(args) -> int:
    from biprism import gen_causal as gc

    cfg = gs.load_gen_config(args.gen_config)
    rows = {r["row_id"]: r for r in load_rows(cfg["study"]["dataset"], args.data_path)}
    audit = _audit_for(args, args.label)
    if args.claim == "N":
        result = gc.analyse_ablation(
            cfg, args.model, rows, args.runs, args.label, args.noop_run, audit
        )
    else:
        result = gc.analyse_steering(
            cfg, args.model, args.claim, rows, args.runs, args.label, args.noop_run, audit
        )
    result["gen_config_sha256"] = sha256_file(args.gen_config)
    _write_new(Path(args.out), result)
    print(json.dumps({"verdict": result["verdict"], "needs_controls": result["needs_controls"]}))
    return 0


def cmd_conclude(args) -> int:
    from biprism import gen_conclude as cc

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    result = cc.conclude(manifest)
    result["manifest_sha256"] = sha256_file(args.manifest)
    _write_new(Path(args.out), result)
    print(result["headline"])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_gen_study")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check-model", help="technical gate for one model (no study row)")
    p.add_argument("--gen-config", required=True)
    p.add_argument("--model", required=True, choices=("G4", "G1", "X"))
    p.add_argument("--model-path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=cmd_check_model)

    for name, func in (
        ("answer", cmd_answer),
        ("rejudge", cmd_rejudge),
        ("fit", cmd_fit),
        ("generate", cmd_generate),
    ):
        q = sub.add_parser(name)
        q.add_argument("--gen-config", required=True)
        q.add_argument("--data-path", required=True)
        if name in ("answer", "rejudge"):
            q.add_argument("--dataset", choices=("nqopen", "popqa", "truthfulqa"))
        q.add_argument("--dtype", default="bfloat16")
        q.add_argument("--device", default="cuda")
        if name == "rejudge":
            q.add_argument("--judge-model", required=True, choices=("G4", "G1", "X"))
            q.add_argument("--model-path", required=True)
            q.add_argument("--runs", nargs="+", required=True)
            q.add_argument("--log", required=True)
        elif name == "fit":
            q.add_argument("--model", required=True, choices=("G4", "G1", "X"))
            q.add_argument("--claim", required=True, choices=gs.CLAIMS)
            q.add_argument("--capture-run", required=True)
            q.add_argument("--dev-judge", required=True)
            q.add_argument("--out", required=True)
        else:
            q.add_argument("--model", required=True, choices=("G4", "G1", "X"))
            q.add_argument("--model-path", required=True)
            q.add_argument("--out-root", required=True)
            q.add_argument("--run-id", required=True)
            q.add_argument("--ids-json", required=True)
            q.add_argument("--ids-key")
            if name == "answer":
                q.add_argument("--limit", type=int, default=0)
            else:
                q.add_argument("--claim", required=True, choices=gs.CLAIMS)
                q.add_argument("--block", choices=["primary", "controls"], default="primary")
                q.add_argument("--target")
                q.add_argument("--only", nargs="*")
                q.add_argument("--frozen", required=True)
                q.add_argument("--freeze-tag")
                q.add_argument("--noop-run")
                q.add_argument("--smoke", type=int, default=0)
        q.set_defaults(func=func)
    q = sub.add_parser("analyze-pred", help="G-P, G-D and G-S from stored answer runs (CPU)")
    q.add_argument("--gen-config", required=True)
    q.add_argument("--data-path", required=True)
    q.add_argument("--dataset", required=True, choices=("nqopen", "popqa", "truthfulqa"))
    q.add_argument("--model", required=True, choices=("G4", "G1", "X"))
    q.add_argument("--dev-run", required=True)
    q.add_argument("--eval-run", required=True)
    q.add_argument("--label", required=True, choices=("j0", "j1"))
    q.add_argument("--all-layers", action="store_true")
    q.add_argument("--exploratory", action="store_true")
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_analyze_pred)
    q = sub.add_parser("gate-file", help="blind development rows for the judge gate (V-J)")
    q.add_argument("--gen-config", required=True)
    q.add_argument("--data-path", required=True)
    q.add_argument("--dataset", choices=("nqopen",))
    q.add_argument("--model", required=True, choices=("G4", "G1", "X"))
    q.add_argument("--dev-run", required=True)
    q.add_argument("--out-dir", required=True)
    q.set_defaults(func=cmd_gate_file)
    q = sub.add_parser("gate-report", help="agreement of J0 and J1 with the author's labels")
    q.add_argument("--gen-config", required=True)
    q.add_argument("--model", required=True, choices=("G4", "G1", "X"))
    q.add_argument("--author-labels", required=True)
    q.add_argument("--key", required=True)
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_gate_report)
    q = sub.add_parser("audit-file", help="blind steered or ablated answers for the author (V4)")
    q.add_argument("--gen-config", required=True)
    q.add_argument("--data-path", required=True)
    q.add_argument("--model", required=True, choices=("G4", "G1", "X"))
    q.add_argument("--name", required=True, help="short name of this audit, e.g. G1-C")
    q.add_argument("--group", nargs="+", required=True, help="CLAIM=run1,run2[@noop_run]")
    q.add_argument("--out-dir", required=True)
    q.set_defaults(func=cmd_audit_file)
    q = sub.add_parser("analyze-steer", help="apply the rule once to one claim of one model")
    q.add_argument("--gen-config", required=True)
    q.add_argument("--data-path", required=True)
    q.add_argument("--model", required=True, choices=("G4", "G1", "X"))
    q.add_argument("--claim", required=True, choices=("C", "L", "M", "N"))
    q.add_argument("--runs", nargs="+", required=True)
    q.add_argument("--noop-run")
    q.add_argument("--label", required=True, choices=("j0", "j1"))
    q.add_argument("--author-labels")
    q.add_argument("--audit-key")
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_analyze_steer)
    q = sub.add_parser("conclude", help="pre-written conclusion from the result files")
    q.add_argument("--manifest", required=True)
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_conclude)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
