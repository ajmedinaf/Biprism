<img src="docs/media/biprism-mark.svg" alt="Biprism optical mark" width="96" align="right">

# Biprism

**See beyond behavior.**

Biprism is an early-stage research project for studying the internal representations of large language models. It is being developed as part of the Master's thesis _Mechanistic Interpretability for Safety Assurance in Large Language Models_.

The name comes from the optical biprism, which brings two wavefronts into overlap so their interference can reveal properties of light. The research has a similar motivation. A model's responses show what it did. Measurements and controlled interventions inside the model can help investigate how it produced those responses.

## Research direction

Biprism aims to support repeatable analysis of intermediate representations, comparison with behavioral baselines, and controlled interventions that test specific causal claims. Candidate techniques include sparse autoencoders for decomposing activations and activation patching for estimating the effect of changing a model component under a defined protocol. [Gemma Scope 2 technical report](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/Gemma_Scope_2_Technical_Paper.pdf) · [Zhang and Nanda on activation patching](https://arxiv.org/abs/2309.16042)

One research hypothesis is that internal representations can add predictive information about answer correctness beyond behavioral baselines. Whether that holds beyond the evaluated settings, whether the signals are used causally, and how robust they are remain open. Any safety-relevant interpretation depends on the experimental protocol, the controls, and the limits of the evidence.

## Research status

Three preregistered studies were run once each (2026-12). The numbers, limits and the audit behind them are in the [closure report](docs/validation/closure-report.md) and the [evidence audit](docs/validation/pre-gen-001-audit.md); interpretation belongs to the thesis author.

| Line | Status | Statement, for the evaluated models, datasets and judges only |
| --- | --- | --- |
| Reliability monitor | closed with evidence | On NQ-Open, a linear readout of the layer-17 residual stream of Gemma 3 4B IT adds about 0.03 Brier to an output-side predictor of answer correctness; about 70% of that information is already present before the answer. The effect is smaller and judge-dependent in Phi-3.5-mini and not shown for Gemma 3 1B IT. Predictive, not causal. |
| Hidden objective detection | evaluated once, inconclusive (instructed objective only) | In Gemma 3 4B IT, on multiple-choice NQ-Open questions where the prompt instructs a wrong choice, the layer-17 readout adds 0.0114 Brier (0.0062 to 0.0167) to the output-side predictor for "the model knows the key", but the frozen rule is not met and the question state alone does as well ([PRE-MIS-002](docs/preregistration/PRE-MIS-002.md), labels by rule, no judge). Nothing about spontaneous misalignment. The free-text variant PRE-MIS-001 was also run once (labels by the owner, judge gate passed) and is not evaluated because the manipulation gate failed (wrong-answer rate 0.59 in A, 0.77 in B). |
| Causal auditing | closed with evidence | No steering or ablation effect on correctness larger than 0.03 was found for the tested readout directions of Gemma 3 4B IT; Phi-3.5-mini is negative for 5 of 6 targets under the cross-model judge and inconclusive for one; Gemma 3 1B IT is inconclusive. |

These results do not certify the safety of any model.

## Development status

The repository contains the research package (`src/biprism/`: answer generation, judging, activation capture, SAE decoding, steering and ablation, predictive and causal analysis, preregistered study runners), its tests, the frozen study configurations and preregistrations, and the validation records. On 2026-12-11, in a fresh clone of the committed state with an environment built by `uv sync --locked`, `ruff check` and `ruff format --check` pass and 216 tests pass (7 skipped, which need research assets); in the local research environment the one test that needs the package installed in the interpreter fails for that reason only. The studies need local model weights and datasets that are not in this repository. Tables and figures are rebuilt by `python -m biprism.report` (below). There is no user interface and no published CI run yet, and no SAE-based result is claimed.

## Development setup

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). The development environment and checks are independent of the local research environment.

```shell
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

The GitHub Actions workflow is configured to run these checks on Windows, Linux, and Apple Silicon macOS without an accelerator. See [reproducibility and backend setup](docs/reproducibility.md) for the separate research runtime.

## Rebuilding the tables and figures

The closure report's tables and figures are rebuilt from stored result files, after their SHA-256 is checked against [`docs/validation/pinned-artifacts.json`](docs/validation/pinned-artifacts.json). This needs the lab result files, not model weights or a GPU:

```shell
uv run --locked python -m biprism.report --repo-root . --lab-root <lab folder> --pins docs/validation/pinned-artifacts.json --out <new folder>
```

The output folder must not exist; nothing is overwritten. The line-2 pipeline (`python -m biprism.run_mis_study`, subcommands `ids`, `freeze-manifest`, `answer`, `score`, `gate-file`, `gate-report`, `analyze`) is described in the [PRE-MIS-002 runbook](docs/preregistration/PRE-MIS-002-runbook.md). The study has been run once and its result is write-once; it must not be rerun on the same rows.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/biprism/` | Python package for the research code. |
| `tests/` | Development checks that run without research assets. |
| `configs/` | Frozen study configurations. |
| `docs/preregistration/` | Preregistrations, runbooks and the freeze manifest. |
| `docs/validation/` | Sample draws, validation records, the evidence audit and the closure report. |
| `docs/` | Research scope, reproducibility guidance, licensing decision, and product mark. |
| `.github/workflows/` | Cross-platform continuous integration. |

[Contributing](CONTRIBUTING.md) · [Citing Biprism](CITATION.cff) · [Security](SECURITY.md) · [License: Apache 2.0](LICENSE) · [License decision](docs/licensing.md)
