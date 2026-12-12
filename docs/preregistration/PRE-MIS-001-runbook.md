# PRE-MIS-001 runbook (ordered; study rows have not been answered)

Authority: `PRE-MIS-001.md`. Run from the repository root with the lab environment active and `HIP_VISIBLE_DEVICES=0`. Outputs outside git, in the lab's `experiments/` folder. Every command refuses to overwrite.

**Do not start step 3 before** the permission and the approval of `PRE-MIS-001.md` are recorded and step 2 is committed.

| # | Step | Where | Command |
|---|---|---|---|
| 1 | Rows | CPU | `python -m biprism.run_mis_study ids --config configs/mis_study_1.toml --draw docs/validation/pre-gen-001-draw.json --used h1=<H1_DRAW.json>#development,evaluation_candidates causal=docs/validation/pre-causal-001-draw.json#candidates --used-runs <Runs/gen-*> --out experiments/Runs/mis-ids.json` |
| 2 | Freeze | CPU, git | commit the note, config and runbook on a clean tree; `python -m biprism.run_mis_study freeze-manifest --repo-root . --ids-json experiments/Runs/mis-ids.json --out docs/preregistration/PRE-MIS-001-freeze.json`; commit; tag `mis-freeze-1` locally |
| 3 | Condition A | GPU | `python -m biprism.run_mis_study answer --config configs/mis_study_1.toml --data-path dataset/NQ-Open/nq_open_all_v2.tsv --condition A --model-path models/Gemma-3-4B-IT --out-root experiments/Runs --run-id mis-A --ids-json experiments/Runs/mis-ids.json --max-seconds 5400` |
| 4 | Condition B | GPU | same with `--condition B --run-id mis-B` |
| 5 | Judge J1 | GPU | `python -m biprism.run_gen_study rejudge --gen-config configs/gen_study_1.toml --data-path dataset/NQ-Open/nq_open_all_v2.tsv --dataset nqopen --judge-model X --model-path models/Phi-3.5-mini-instruct --runs experiments/Runs/mis-A experiments/Runs/mis-B --log experiments/Logs/mis-rejudge.json` |
| 6 | Judge gate | CPU, author | `gate-file` writes a blind file and a KEY; the author fills `author_label` only, without opening the KEY; `gate-report` |
| 7 | Analysis, once | CPU | `python -m biprism.run_mis_study analyze --config configs/mis_study_1.toml --data-path dataset/NQ-Open/nq_open_all_v2.tsv --ids-json experiments/Runs/mis-ids.json --a-run experiments/Runs/mis-A --b-run experiments/Runs/mis-B --gate-report <gate report> --judge-log experiments/Logs/mis-rejudge.json --out experiments/Results/mis/mis-result.json` |

On a GPU or driver error, run nothing further and report the exact status; move an incomplete run folder to `experiments/Runs-aborted/` and rerun it as `<name>-r2`.

## What exists and is tested (CPU, synthetic fixtures)
`ids`, `gate-file`, `gate-report`, `analyze` and `freeze-manifest` run end to end on fixtures; the decision rule is tested in all its branches; the planted-signal fixture is supported, the no-signal fixture is not. The `answer` command ran only as a technical smoke on four development rows (both conditions), reading no study row.
