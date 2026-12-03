# PRE-GEN-001 runbook (ordered; study runs have not started)

Authority: `PRE-GEN-001.md`. Commands are from the repository root with the lab environment active. Large files stay outside git.

| # | Step | Where | Command or action |
|---|---|---|---|
| 1 | Download G1 and X from their official repositories; record license, revision and file hashes | author (network) | into `models/Gemma-3-1B-IT/` and `models/Phi-3.5-mini-instruct/`; never overwrite an existing model folder |
| 2 | Technical gate per model: layer count, residual width, finite residuals, identity hook equals plain generation, checkpoint hashes. Reads no study row | GPU, minutes | `python -m biprism.run_gen_study check-model --gen-config configs/gen_study_1.toml --model G1 --model-path models/Gemma-3-1B-IT --out experiments/Runs/gen-check-G1.json`, same for `X` and for `G4` |
| 3 | If a layer count differs from `configs/gen_study_1.toml`, recompute the layers with the depth rule (`biprism.gen_study.layers_for`), update the config and the note's section 3 and record it under "Changes before the freeze". If X fails the gate, switch to the fallback and repeat | CPU | |
| 4 | Fresh predictive draw (seed 46), CPU only | CPU | `python docs/validation/pre-gen-001-draw.py TABLE.tsv H1_DRAW.json docs/validation/pre-causal-001-draw.json docs/validation/pre-gen-001-draw.json` |
| 5 | Development capture for the new models (answers, judge, all six layers); judge-gate files (40 blind rows per answering model and judge); author labels | GPU + author | **to be implemented and tested before use**: `run_gen_study answer`, `rejudge`, `gate-file` |
| 6 | Fit readouts and directions per model; hash the vectors | CPU | **to be implemented**: `fit` over six layers (predictive) and the causal layers |
| 7 | Freeze: tag `gen-freeze-1` listing the hashes of the note, the config, the draw files, the vectors, the model files and the check reports | git | after the author approves the final note |
| 8 | T1 predictive, T2 causal new models, T3 G4 extensions, T4 cross-model judge pass, in that order | GPU, about 123 h | **to be implemented**: `generate` generalised to the model key, ablation mode with development means, `analyze` per claim family, then `controls` for candidate targets only |

What exists and is tested on the CPU: the layer rule and the configuration check, the steering rule per model and layer set (reusing `causal_study.evaluate_study`), the ablation conditions and rule (G-N), the share of the gain before the answer (G-S), the depth profile, the judge concordance (G-J), the pre-written conclusion wording, the fresh-draw script and the layer-count check. What is not written yet: every GPU step marked above, and nothing of it has been run on a real model.


## Commands written after the first version (CPU-tested; see "Changes before the freeze")

- `answer --model KEY --model-path P --ids-json IDS [--ids-key K] [--dataset D] --run-id R` writes answers, J0 verdicts, p-true and the six layers (`last_{L}`, `prompt_last_{L}`).
- `rejudge --judge-model KEY --model-path P --runs R1 R2 ... --log LOG [--dataset D]` writes `*.j1.jsonl` beside each answers file (J1).
- `gate-file` / `gate-report`: 40 blind development rows per answering model and the agreement of J0 and J1 with the author; J1 enters only if it passes.
- `fit --claim C|L|M|N`, then `generate --claim ... --block primary|controls` per model (smoke: `--smoke 20`).
- `analyze-pred` (G-P, G-D with `--all-layers`, G-S), `audit-file` / `analyze-steer` (G-C, G-L, G-M, G-N), `conclude` (section 9 wording).
