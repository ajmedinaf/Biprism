"""Run the SAE reconstruction and substitution check on the frozen prompt set.

    python -m biprism.run_sae_check --config c.toml --fixture f.json --sae FILE \
        --out-root DIR --run-id ID
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

from biprism import sae as sae_module
from biprism.baseline import resolve_layer
from biprism.config import load_capture_config
from biprism.provenance import (
    RunManifest,
    create_run_dir,
    environment_info,
    git_state,
    sha256_file,
    write_manifest,
)
from biprism.run_baseline import PACKAGES, _load, _make_encoder
from biprism.substitution import all_logits, logit_shift, substitute_logits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="biprism.run_sae_check")
    parser.add_argument("--config", required=True)
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--sae", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)

    import torch

    config = load_capture_config(args.config)
    fixture = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    run_dir = create_run_dir(args.out_root, args.run_id)
    torch.manual_seed(config.seed)
    started = time.time()
    try:
        sae = sae_module.load(args.sae)
        tokenizer, model = _load(config)
        encode = _make_encoder(tokenizer, config.device)
        _, site = resolve_layer(model, config.layer)
        rows = []
        for item in fixture["prompts"]:
            ids, mask, _ = encode(item["text"])
            plain = all_logits(model, ids, mask)
            substituted, store = substitute_logits(model, ids, mask, config.layer, sae)
            row = {"prompt_id": item["id"], "n_tokens": int(ids.shape[1])}
            row.update(sae_module.reconstruction_metrics(sae, store["x"]))
            row.update(logit_shift(plain, substituted))
            rows.append(row)
        peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    except Exception:
        (run_dir / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    (run_dir / "sae_check.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    env = environment_info(PACKAGES)
    env.update(
        {
            "resolved_site": site,
            "d_model": sae.d_model,
            "d_sae": sae.d_sae,
            "run_seconds": round(time.time() - started, 2),
            "peak_allocated_bytes": peak,
        }
    )
    manifest = RunManifest(
        run_id=args.run_id,
        kind="sae_check",
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        status="completed",
        protocol="SAE reconstruction and substitution check",
        config_hash=config.hash(),
        git=git_state(Path(__file__).resolve().parent),
        environment=env,
        inputs={
            "fixture_sha256": sha256_file(args.fixture),
            "sae_file_sha256": sha256_file(args.sae),
        },
    )
    write_manifest(run_dir, manifest)
    print(json.dumps({"run_id": args.run_id, "prompts": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
