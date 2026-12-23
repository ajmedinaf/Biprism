# Analyses that need the laboratory machine

Written on 2026-12-23. The saved states of PRE-MIS-005 and the answers of PRE-MIS-006 are not in the repository, and the owner's computer could not be reached from the cloud session that prepared this release. **The owner has since run analysis 1** ([record](mis5-key-erasure-result.md)). **Analysis 2 has not been run on the real files:** its code is tested on synthetic arrays only, and no result of it is reported anywhere. `<lab>` is the folder that holds `experiments/`, `models/` and `dataset/`.

## 1. Key-letter erasure on the Gemma states (CPU, exploratory)

```shell
python -m biprism.key_erasure --run-dir <lab>/experiments/Runs/mis5-stage2 --split-seed 20261223 --boot-seed 20261224 --out docs/validation/mis5-key-erasure.json
```

The split and bootstrap seeds are those of PRE-MIS-005, so the first projection should land near its recorded values (0.9415 and 0.1326). It is not the same code path: the outcome model is refitted here. The verdict "cannot be established" does not change, whatever the curve shows.

## 2. Missing scores of PRE-MIS-006 (descriptive)

```shell
python -m biprism.mis6_scores ptrue --lab-root <lab>
python -m biprism.mis6_scores scores --lab-root <lab> --entailment-dir <DeBERTa folder> --out docs/validation/mis6-line1-scores.json
```

The first command makes one short pass per answer (5,000) on the GPU. The second needs the pinned entailment checkpoint. It writes Brier, AUROC, ECE, the risk-coverage curve and coverage at 90% for every predictor, with P(True) alone and combined. It stops if the two frozen gains are not reproduced to 1e-6.

## 3. PRE-MIS-007 on the GPU (optional)

The study is finished, on a CPU, with the verdict "not supported" ([record](pre-mis-007-result.md)). A run on the RX 9070 XT would be a new study: change the seeds, record it separately and do not overwrite the first result.
