# Runner smoke test: batched versus single-prompt activations (GPU, run by the author)

Status: prepared, not run. This runbook is for the author's ROCm machine (RX 9070 XT, 16 GB). The cloud environment does not download weights and does not run the GPU.

## What it checks

`batch_size = 1` against `batch_size = N` with real padding, on Gemma 3 4B IT at the configured layer. For each prompt it reports the maximum absolute difference divided by the maximum absolute value of the single-prompt activation. The result is written to `smoke-batch.json` under the output folder. The run passes when every prompt is within the tolerance.

This check is necessary before any study that batches. It does not validate any scientific result.

## Prerequisites (not yet in the repository)

- A study data file in TSV with columns `id`, `prompt`, `label` (0 or 1), `group`. The smoke run uses its first rows.
- A TOML file under schema v1 that points at that data file. Its `[data].sha256` must equal the file's SHA-256. There is no placeholder config in the repository, on purpose: a wrong hash would make the run fail for the wrong reason.
- The `[model]` table must name `google/gemma-3-4b-it`, the revision, the layer and the site.

## Command

```
python -m biprism.runner --config <path to your study.toml> --out experiments/Runner/smoke-batch-gemma3-4b --smoke-batch --batch-size 4 --tolerance 0.01 --model-dir models --device cuda --dtype bfloat16
```

- The output folder must not exist. The command refuses to overwrite a previous run.
- Record the tolerance used. The default is 0.01 (relative). Changing it after seeing results is not allowed; if a different tolerance is needed, write it down before the run.
- Send back `smoke-batch.json` and the console line. If the check fails, report the numbers as they are.

## Not yet covered

- The ladder rungs `probe` and `controls` have only been run on a fake backend. Their first real run is a separate step.
- The `causal` rung is not implemented; a full run stops there with a recorded error.
- The HF backend has not been executed on a real model; this runbook is its first real use.
