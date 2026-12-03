"""Command line of PRE-GEN-001 (GPU steps added in stages).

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
from pathlib import Path

from biprism import gen_study as gs
from biprism import modelio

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
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
