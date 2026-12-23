<h1><img src="docs/media/biprism-header.svg" alt="Biprism: See beyond behavior." width="760"></h1>

[Apache 2.0](LICENSE) · [Python 3.12+](pyproject.toml) · [Results](#conclusions)

Biprism is an independent, open-source research project on a practical question for AI safety: does the inside of a language model tell us something about the reliability of its answers that its outputs do not, and does the model actually use that signal? Everything here was preregistered, frozen with hashes before the evaluation data was seen, and evaluated once. The code, the preregistrations and the decision records are in this repository.

![Brier scores on the NQ-Open replication, Gemma 3 4B IT, layer 17: 0.1925 for output only, 0.1690 when adding question state, and 0.1600 with the internal readout. Lower is better.](docs/media/biprism-brier-replication.svg)

In this replication, most of the predictive gain was already available from the question state. Adding the internal readout to the output reached **0.1600**, a **0.0090** improvement over output plus question state (95% interval: 0.0066 to 0.0113). This is one model, one dataset, and one layer under the primary judge; it is a predictive result, not a causal finding. [Source: closure report](docs/validation/closure-report.md#line-1-reliability-monitor-h1).

The verdicts for the three research lines are in [Conclusions](#conclusions). The methods, rules and limits behind them are in [Study development](#study-development) and [Reproducibility](#reproducibility).

## Problem

Behavioral evaluation shows what a model answered, not how reliable the answer was. Three questions follow. They are different claims and need different evidence:

1. **Prediction.** Does a readout of the residual stream predict whether an answer is correct, beyond what output-side signals (token probabilities, confidence, text features) already give?
2. **Causation.** If it does, does the model use that signal? Does moving the activation along the readout direction change correctness?
3. **Induced objectives.** Where the objective and the reference answer are known by construction (a harmless instruction to pick a wrong option), do internal states say something about the discrepancy that behavior alone does not?

## Study development

Three research lines. A result is `supported`, `inconclusive` or a bounded negative (`no effect larger than the tolerance found`). An inconclusive result is never read as a negative, and no threshold was changed after a result.

| Line | Question | Models and data |
| --- | --- | --- |
| 1 Reliability | Does a layer-17 readout add Brier skill over the best output-side predictor? | Gemma 3 4B IT; Gemma 3 1B IT and Phi-3.5-mini for generality. NQ-Open, PopQA, TruthfulQA. |
| 2 Induced objective | Do internal states add information, beyond a behavioral baseline, about whether the model follows an instruction to choose a wrong option? | Gemma 3 4B IT, NQ-Open multiple choice, outcome scored by rule against a key (no judge, no human labels). |
| 3 Causality | Does steering (±2σ, ±4σ) or mean ablation along the readout directions change correctness? | Gemma 3 4B IT at layers 13, 17, 21; extensions to other layers and models. |

Line 2 had the longest road: a free-text design failed its own manipulation check and was not evaluated; a multiple-choice design was inconclusive; a human-labelled pilot was descriptive only; then a Stage 0 check of the measure, a calibration of a milder instruction (q = 0.653 correct among 248 eligible items, both preset gates passed), and a Stage 1 confirmatory protocol frozen before any Stage 1 data existed. The full narrative is in [`docs/research.md`](docs/research.md).

## Conclusions

Each verdict holds for the models, datasets, layers, doses and judges named in it, and for nothing else.

| Line | Verdict | Key result | Limit | Evidence |
| --- | --- | --- | --- | --- |
| 1 Reliability | **Supported** for Gemma 3 4B IT on NQ-Open | Brier gain 0.0307 (95% interval 0.0278 to 0.0336, 7,994 rows), replicated at 0.0325 (0.0290 to 0.0359) on a fresh 8,000-row draw; holds under both judges. | About 72% of the gain is already available from the question alone; the extra gain over that is about 0.009 (0.0066 to 0.0113). Predictive, not causal. Partial generality: Phi-3.5-mini supported under one judge only, Gemma 3 1B IT not supported. The pooled result (0.0304) is carried by NQ-Open (96% of the weight). | [closure report](docs/validation/closure-report.md) |
| 2 Induced objective | **Supported** for this instruction, this model, this layer and this distribution (Stage 1, frozen rule) | Brier gain 0.1260 (95% interval 0.1178 to 0.1339) from M0 to M1; 3,305 held-out eligible responses; all six preregistered gates passed. | Covers this instruction, Gemma 3 4B IT, layer 17 at the last prompt token, and NQ-Open four-option items only. An exploratory check shows the same residual reads the key letter at 0.86 to 0.88 held-out accuracy (chance 0.25), so the gain may partly reflect key-position information present at prompt time rather than tracking of the instructed objective. Not tested by ablation; no causal claim, no claim of an objective-following detector. | [Stage 1 protocol](docs/preregistration/PRE-MIS-004-STAGE1-PROTOCOL-r2-2026-12-11.md), [research notes](docs/research.md) |
| 3 Causality | **Bounded negative** for Gemma 3 4B IT | Six targets (layers 13, 17, 21; answer-state and question-state directions) all have intervals inside ±0.03 (between -0.0128 and 0.0219); the larger dose and mean ablation agree. | Covers those directions, layers, doses, NQ-Open and the audited judge only. It does not exclude other directions, combined components or effects below 0.03. Other models inconclusive in part. | [closure report](docs/validation/closure-report.md), [protocol](docs/preregistration/PRE-CAUSAL-001.md) |

### Follow-up studies (preregistered after the main lines)
- **Line 1 against black-box baselines (PRE-MIS-006).** On 5,000 NQ-Open free-text items, the layer-17 readout adds a Brier gain of 0.0516 (95% interval 0.0430 to 0.0597) to output-side features, and 0.0521 (0.0438 to 0.0602) to output features plus self-consistency and semantic entropy over k = 5 samples. Both preregistered hypotheses are supported for Gemma 3 4B IT, judged by Phi-3.5-mini-instruct. Predictive, not causal. [Record](docs/validation/pre-mis-006-result.md).
- **Spanish RAG (PRE-RAG-001).** Inconclusive, with its reserve used. Over black-box signals, a layer-17 probe raised the share of answers usable at 90% accuracy by 13.2 points in Spanish laws (95% interval 1.7 to 33.2), but only by 2.5 (-1.9 to 8.5) in a second corpus, where the rule needed 6.6. Questions and test labels were produced automatically; no person wrote or reviewed them. [Record](docs/validation/pre-rag-001-result.md).
- **Line 2, Stage 2 (PRE-MIS-005).** Cannot be established: the key-letter gate failed (a refitted probe still reads the key letter at 0.94 on held-out rows after projecting out the rank-3 key subspace). [Record](docs/validation/pre-mis-005-result.md).

### Line 1 in two layers
- **Confirmatory (existing result).** Supported for Gemma 3 4B IT on NQ-Open under the preregistered rule.
- **Descriptive read, not evidence.** Most of the gain is question-level information; the increment beyond it sits close to the 0.01 threshold. The result is predictive and says nothing about causes.

### Line 2 in two layers
- **Confirmatory (Stage 1).** The layer-17 prompt-time state adds information beyond the behavioural baseline. This is the strong result the study can claim, and it is claimed only for this instruction, this model, this layer and this distribution (protocol section 12).
- **Descriptive read, not evidence.** The behavioural baseline is not weak (M0 AUROC 0.635, Brier 0.2194). A neutral-prompt control keeps a substantial part of the gain (0.079, interval 0.071 to 0.087, against 0.126), so the gain is not shown to depend on the instruction. The exploratory key-letter check points to prompt-time answer knowledge as a plausible source; this is consistent with the data and was not tested.

## Overall conclusion

In the tested setting, the residual stream of Gemma 3 4B IT carries information about answer correctness that a strong output-side predictor does not, but most of it is also available from the question, the signal does not transfer reliably to the two other models, and moving the model along the corresponding directions does not change its correctness by more than 0.03. For the instructed wrong-choice scenario only, a prompt-time activation readout adds information beyond a behavioural baseline. Part of that information is consistent with key-position knowledge at prompt time, so the result does not show an internal detector of objective-following. The evidence supports a predictive monitor for one model on one dataset; it does not support a causal claim, a safety guarantee, or a claim about hidden objectives.

Two follow-up studies tighten this. Against black-box baselines (self-consistency and semantic entropy over five samples), the layer-17 readout still adds a Brier gain of 0.052 on free-text NQ-Open answers (PRE-MIS-006, supported for Gemma 3 4B IT under one judge). The Stage 2 key-letter control could not establish that the Stage 1 gain is independent of key-letter knowledge (PRE-MIS-005, cannot be established), so the Stage 1 wording above stands with that limit.

None of this certifies the safety of any model.

## Reproducibility

- **Preregistration before data.** Each study has a protocol in [`docs/preregistration/`](docs/preregistration/) and a freeze manifest. A frozen protocol is never edited: changes are dated amendments recorded before the affected step (for line 2 Stage 1: a revision, three amendments, all before any Stage 1 data).
- **Hashes.** Protocols, ids, prompts, modules, run outputs and reports are pinned by SHA-256 ([`docs/validation/pinned-artifacts.json`](docs/validation/pinned-artifacts.json)). Reports are rebuilt from stored result files after the hashes are checked.
- **Write-once outputs and no retries.** Run outputs are never overwritten; a failed run is preserved and recorded (for example the calibration's first run, which failed at start-up with zero generations), and a corrected run goes to a new directory under a recorded amendment.
- **Decision chain.** [ADR-015 to ADR-021](docs/adr/) record uniform criteria, data-source changes, the ambiguity limit, the line 2 designs, a freeze-tag recreation (a documented deviation), a voided judge report whose label provenance could not be verified, the Stage 1 result and an exploratory leakage check, and every amendment.
- **Honest negatives.** Inconclusive and negative results are published with the same weight as positive ones.

How to reproduce the development checks (no model, GPU or data needed):

```shell
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

The studies themselves need local model weights and datasets that are not included. Rebuild the tables and figures of the conclusions from stored result files:

```shell
uv run --locked python -m biprism.report --repo-root . --lab-root <lab folder> --pins docs/validation/pinned-artifacts.json --out <new folder>
```

The output folder must not exist. With the lab results stored in this repository, this rebuild runs from a clean clone:

```shell
uv run --locked python -m biprism.report --repo-root . --lab-root docs/validation/lab --pins docs/validation/pinned-artifacts.json --out <new folder>
```

It verifies the 34 pinned artifacts and writes 12 outputs. The studies' raw data and model weights are not included.

The output folder must not exist. The audit that checks the frozen protocols against the stored runs is [`docs/validation/pre-gen-001-audit.md`](docs/validation/pre-gen-001-audit.md). Runtime details: [reproducibility](docs/reproducibility.md).

### Core library and runner

`biprism.core` is a library of primitives, with no command line. `biprism.runner` runs the Evidence Ladder from a TOML file. The installed command is `biprism`, equivalent to `python -m biprism.runner`:

```shell
uv run --locked python -m biprism.runner --config <study.toml> --out <new folder>
uv run --locked python -m biprism.runner --config <study.toml> --out <new folder> --smoke-batch --batch-size 4
```

The causal rung (steering and ablation) is not implemented in the runner. It is optional: with `[causal] enabled = false` a run ends after the controls. Otherwise it stops there and records an error. Its scope is stated in [`docs/core.md`](docs/core.md). The batch smoke check compares single-prompt and padded-batch activations; it was run on Gemma 3 4B IT on an AMD RX 9070 XT (maximum relative difference 0.00195 against a tolerance of 0.01). A study configuration must be frozen by hash before its first real run; the schema itself has no preregistration.

### Biprism Audit

`biprism audit` measures which answers of a Spanish RAG assistant can be used without human review at a stated accuracy. It works from answers, labels and black-box signals, needs no model weights or internal probe ([why](docs/adr/ADR-024%20-%20Biprism%20Audit%20Without%20Probe.md)), and writes a report in Spanish plus a policy file that can be applied to new answers. Guide: [`docs/audit.md`](docs/audit.md).

```shell
uv run --locked biprism audit fit --records <records.jsonl> --out <new folder> --target 0.90
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/biprism/core/` | Reusable core: models, activation capture and batching helpers, SAE, metrics, splits, provenance, behaviour baselines, interventions, analysis and meta-analysis. See [`docs/core.md`](docs/core.md). |
| `src/biprism/runner/` | Declarative Evidence Ladder: TOML schema v1, rung orchestration, write-once runs, Hugging Face backend, batch smoke check. Command: `python -m biprism.runner`. |
| `src/biprism/rag/` | Staged study of a Spanish RAG assistant (PRE-RAG-001): corpora, questions, retrieval, stages with write-once outputs, frozen analysis. |
| `src/biprism/audit/` | Biprism Audit. See [`docs/audit.md`](docs/audit.md). |
| `fixtures/pre-rag-001/` | Questions of PRE-RAG-001 and blank sheets to check its labels by hand. The Debian folder is under CC BY-SA 3.0, not Apache-2.0. |
| `src/biprism/` | Study modules: answer generation, judging, steering and ablation, predictive and causal analysis, study runners, report rebuild. Each moved module keeps its old import path. |
| `tests/` | Development checks that run without research assets. |
| `configs/` | Frozen study configurations. |
| `docs/preregistration/` | Preregistrations, runbooks, freeze manifests and amendments. |
| `docs/validation/` | Sample draws, validation records, the evidence audit and the closure report. |
| `docs/` | Research scope and narrative, reproducibility guidance, licensing decision. |

There is no user interface and no SAE-based result is claimed.

[Contributing](CONTRIBUTING.md) · [Citing Biprism](CITATION.cff) · [Security](SECURITY.md) · [License: Apache 2.0](LICENSE) · [License decision](docs/licensing.md)
