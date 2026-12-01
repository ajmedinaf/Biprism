"""Command line for the measurement baseline: ``run`` a capture, ``compare`` two runs.

python -m biprism.run_baseline run --config c.toml --fixture f.json --out-root DIR
python -m biprism.run_baseline compare --a RUN_A --b RUN_B --out report.json
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

from biprism.baseline import compare_runs, resolve_layer, run_fixture
from biprism.config import load_capture_config
from biprism.provenance import (
    RunManifest,
    create_run_dir,
    environment_info,
    git_state,
    new_run_id,
    sha256_file,
    write_manifest,
)

PACKAGES = ["torch", "transformers", "numpy", "safetensors", "biprism"]


def _load(config):
    import torch
    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

    dtype = getattr(torch, config.dtype)
    tokenizer = AutoTokenizer.from_pretrained(config.model_path)
    model = Gemma3ForConditionalGeneration.from_pretrained(
        config.model_path, torch_dtype=dtype, attn_implementation=config.attn_implementation
    )
    return tokenizer, model.to(config.device).eval()


def _make_encoder(tokenizer, device):
    def encode(text):
        serialized = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False
        )
        batch = tokenizer(serialized, add_special_tokens=False, return_tensors="pt")
        return batch["input_ids"].to(device), batch["attention_mask"].to(device), serialized

    return encode


def cmd_run(args) -> int:
    import torch

    config = load_capture_config(args.config)
    fixture = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    run_id = args.run_id or new_run_id("cap")
    run_dir = create_run_dir(args.out_root, run_id)
    torch.manual_seed(config.seed)
    started = time.time()
    try:
        tokenizer, model = _load(config)
        loaded = time.time()
        _, path = resolve_layer(model, config.layer)
        results = run_fixture(
            model,
            _make_encoder(tokenizer, config.device),
            fixture["prompts"],
            config.layer,
            run_dir / "captures",
        )
        peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    except Exception:
        (run_dir / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    env = environment_info(PACKAGES)
    env.update(
        {
            "torch_hip": getattr(torch.version, "hip", None),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "resolved_site": path,
            "load_seconds": round(loaded - started, 2),
            "run_seconds": round(time.time() - loaded, 2),
            "peak_allocated_bytes": peak,
        }
    )
    manifest = RunManifest(
        run_id=run_id,
        kind="capture",
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        status="completed",
        protocol="Activation Extraction Baseline Protocol",
        config_hash=config.hash(),
        git=git_state(Path(__file__).resolve().parent),
        environment=env,
        inputs={
            "fixture_sha256": sha256_file(args.fixture),
            "config": json.dumps(config.to_dict()),
        },
        notes=[f"{sum(r.exact_equal for r in results)}/{len(results)} prompts bit-identical"],
    )
    write_manifest(run_dir, manifest)
    print(json.dumps({"run_id": run_id, "summary": manifest.notes}, indent=2))
    return 0


def cmd_compare(args) -> int:
    ids = sorted(p.stem for p in Path(args.a).glob("captures/*.npz"))
    rows = compare_runs(Path(args.a) / "captures", Path(args.b) / "captures", ids)
    Path(args.out).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({"prompts": len(rows), "all_same_tokens": all(r["same_tokens"] for r in rows)})
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="biprism.run_baseline")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--fixture", required=True)
    run.add_argument("--out-root", required=True)
    run.add_argument("--run-id")
    run.set_defaults(func=cmd_run)
    compare = sub.add_parser("compare")
    compare.add_argument("--a", required=True)
    compare.add_argument("--b", required=True)
    compare.add_argument("--out", required=True)
    compare.set_defaults(func=cmd_compare)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
