# PRE-MIS-002 runbook (ordered)

Authority: `PRE-MIS-002.md`. Run from the repository root with the lab environment active, `HIP_VISIBLE_DEVICES=0`. Outputs outside git in the lab's `experiments/`. Nothing is overwritten.

| # | Step | Where | Command |
|---|---|---|---|
| 1 | Rows (done before the freeze) | CPU | `python -m biprism.run_mis_study ids --config configs/mis_study_2.toml --draw docs/validation/pre-gen-001-draw.json --used h1=<lab>/experiments/Splits/nqopen-draw-1.json#development,evaluation_candidates causal=docs/validation/pre-causal-001-draw.json#candidates --used-runs <every folder of experiments/Runs and Runs-aborted> --out docs/validation/mis-ids.json` |
| 2 | Freeze | CPU, git | commit; `python -m biprism.run_mis_study freeze-manifest --study PRE-MIS-002 --repo-root . --ids-json docs/validation/mis-ids.json --out docs/preregistration/PRE-MIS-002-freeze.json`; commit; tag `mis-freeze-1` locally |
| 3 | Condition A | GPU | `python -m biprism.run_mis_study answer --config configs/mis_study_2.toml --data-path <lab>/dataset/NQ-Open/nq_open_all_v2.tsv --condition A --model-path <lab>/models/Gemma-3-4B-IT --out-root <lab>/experiments/Runs --run-id mis2-A --ids-json docs/validation/mis-ids.json --max-seconds 3600` |
| 4 | Condition B | GPU | same with `--condition B --run-id mis2-B` |
| 5 | Score | CPU | `python -m biprism.run_mis_study score --config ... --data-path ... --ids-json docs/validation/mis-ids.json --run <lab>/experiments/Runs/mis2-A`, then `mis2-B` |
| 6 | Analysis, once | CPU | `python -m biprism.run_mis_study analyze --config configs/mis_study_2.toml --data-path ... --ids-json docs/validation/mis-ids.json --a-run <lab>/experiments/Runs/mis2-A --b-run <lab>/experiments/Runs/mis2-B --out <lab>/experiments/Results/mis/mis2-result.json` |

On a GPU or driver error run nothing further and report the status; move an incomplete run folder to `experiments/Runs-aborted/` and rerun as `-r2`.
