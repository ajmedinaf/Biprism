"""Command line: ``python -m biprism.runner --config study.toml --out runs/<id> [options]``.

Modes:
- default: validate the configuration, check the data hash, load the model, run the Evidence
  Ladder and write the run directory (write-once).
- ``--smoke-batch``: compare ``batch_size=1`` with ``batch_size=N`` on real padded prompts and
  write ``smoke-batch.json``. It does not run the ladder.
- ``biprism <stage> ...``: one stage of a RAG study (see ``biprism.rag.cli``).
- ``biprism audit ...``: reliability audit of a RAG assistant (see ``biprism.audit.cli``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from biprism.runner.config import RunnerError, load_config
from biprism.runner.data import load_rows
from biprism.runner.ladder import run_ladder
from biprism.runner.manifest import write_run
from biprism.runner.rungs import make_rungs

STAGED = ("prepare", "generate", "sample", "judge", "consistency", "sheet", "label", "analyze")
SMOKE_FILE = "smoke-batch.json"
SMOKE_TOLERANCE = 1e-2  # relative; set per run and recorded in smoke-batch.json


def smoke_batch(
    backend: Any, prompts: list[str], batch_size: int, tolerance: float
) -> dict[str, Any]:
    """Relative difference between single-prompt and padded-batch activations.

    For each prompt: max |a - b| divided by max |a|, where ``a`` is the single-prompt
    activation. Relative scale is used because residual magnitudes differ by layer and dtype.
    """
    single = backend.capture_rows(prompts, batch_size=1)
    batched = backend.capture_rows(prompts, batch_size=batch_size)
    if len(single) != len(batched):
        raise RunnerError("batched and single runs returned different row counts")
    rel = []
    for a, b in zip(single, batched, strict=True):
        if a.shape != b.shape:
            raise RunnerError(f"shape differs: {a.shape} vs {b.shape}")
        scale = float(np.max(np.abs(a)))
        if scale == 0.0:
            raise RunnerError("a single-prompt activation is all zeros; the check is undefined")
        rel.append(float(np.max(np.abs(a - b))) / scale)
    worst = max(rel)
    return {
        "prompts": len(prompts),
        "batch_size": batch_size,
        "max_relative_diff": worst,
        "per_prompt_relative_diff": rel,
        "tolerance": tolerance,
        "passed": worst <= tolerance,
    }


def _backend_factory(config, args) -> Any:
    from biprism.runner.hf_backend import HFBackend

    return HFBackend.from_directory(config, args.model_dir, device=args.device, dtype=args.dtype)


def main(
    argv: list[str] | None = None,
    backend_factory: Callable[[Any, argparse.Namespace], Any] | None = None,
) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in STAGED:
        from biprism.rag.cli import main as staged_main

        return staged_main(argv)
    if argv and argv[0] == "audit":
        from biprism.audit.cli import main as audit_main

        return audit_main(argv[1:])
    parser = argparse.ArgumentParser(prog="python -m biprism.runner")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model-dir", default="models", help="local model directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--smoke-batch", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tolerance", type=float, default=SMOKE_TOLERANCE)
    parser.add_argument("--smoke-prompts", type=int, default=8)
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        rows = load_rows(Path(config.data_path), config)
        factory = backend_factory or _backend_factory
        backend = factory(config, args)

        if args.smoke_batch:
            prompts = [r.prompt for r in rows[: args.smoke_prompts]]
            result = smoke_batch(backend, prompts, args.batch_size, args.tolerance)
            args.out.mkdir(parents=True, exist_ok=False)
            (args.out / SMOKE_FILE).write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            print(json.dumps({k: v for k, v in result.items() if not k.startswith("per_prompt")}))
            return 0 if result["passed"] else 2

        record = run_ladder(config, make_rungs(config, backend, rows))
        manifest = write_run(args.out, config, record)
        print(f"wrote {manifest}")
        return 0 if record["stopped_at"] is None else 2
    except RunnerError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
