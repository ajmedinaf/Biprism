<img src="docs/media/biprism-mark.svg" alt="Biprism optical mark" width="96" align="right">

# Biprism

**See beyond behavior.**

Biprism is the research software and validation record for the MSc thesis *Mechanistic Interpretability for Safety Assurance in Large Language Models* (Universidad Alfonso X el Sabio, 2026–27). It is a reproducible research tool: it holds the code, tests, frozen study settings, and result records used to measure what a language model's internal representations add to evaluations based only on its outputs.

## 1. Study objective

Behavioral evaluation checks what a model answers. It does not show how the answer was produced, and a correct-looking answer does not guarantee reliability under other conditions. The thesis asks whether activations and other internal representations of a language model provide measurable, reproducible evidence about its reliability and safety beyond behavioral evidence, and whether any such evidence has a causal role in the behavior.

The study has three lines:

1. **Internal reliability monitoring.** Can internal signals predict whether an answer is correct, beyond output-side and behavioral baselines? *Completed as preregistered predictive studies (H1); see section 4.*
2. **Detection of hidden misalignment.** Can internal analysis reveal a gap between observed behavior and a defined objective in a controlled scenario? *Future work: no valid reference condition is available (section 4).*
3. **Causal auditing by intervention.** Do the directions that predict correctness change correctness when intervened on? *A preregistered confirmatory configuration returned a negative result (section 4).*

The scope is deliberately narrow. The studies use one model (Gemma 3 4B Instruct), one residual-stream site for the predictive studies, and short factual question answering. The thesis does not claim absolute safety or a general solution to alignment.

## 2. Technical development

### 2.1 Package layout

The research code lives in `src/biprism/` and is organized by stage of the study:

| Stage | Modules | Role |
| --- | --- | --- |
| Data and splits | `data.py`, `nqopen.py`, `splits.py`, `text.py` | Dataset loaders, seeded grouped development/evaluation splits stored as manifests, and a small text encoder for the text-only baseline. |
| Answers and grading | `answers.py`, `grading.py`, `judge.py`, `ptrue.py` | Greedy answer generation, frozen graders, a local correctness judge checked against manual labels, and a verbalized self-assessment baseline. |
| Capture and provenance | `capture.py`, `baseline.py`, `provenance.py`, `config.py` | Read-only activation capture with integrity checks, paired plain and hooked runs, run provenance (checksums, environment, manifests), and typed TOML configuration. |
| Representations | `sae.py`, `substitution.py`, `run_sae_check.py` | A JumpReLU sparse autoencoder in float32 and a reconstruction-substitution check. |
| Predictors and metrics | `models.py`, `analysis.py`, `metrics.py`, `combine.py`, `final_eval.py` | Small numpy predictors, the predictor ladder on development data, grouped paired bootstrap, the preregistered three-study combination, and the single held-out evaluation. |
| Interventions | `intervene.py`, `run_causal.py`, `run_pilot.py` | Steering and ablation directions, the pre-set causal decision rule, and the development-side pilot command line. |

Command-line entry points (`run_baseline.py`, `run_pilot.py`, `run_causal.py`, `run_sae_check.py`) write run records rather than printing results only.

### 2.2 Protocol

Each study follows the same discipline:

- **Preregistration before execution.** Hypotheses, operational definitions, controls, metrics, and decision rules are fixed in a versioned protocol before the evaluation split is read. Each frozen study has a Git tag (`h1-freeze-1`, `h1-freeze-2`, `h1-freeze-3`).
- **Separate development and evaluation data.** Predictors, layers, and thresholds are chosen on development rows. The evaluation split is scored once.
- **Matched baselines and controls.** Predictors are compared with output-side baselines, with and without question state, and with controls: shuffled labels, random features, and metadata only.
- **Grouped uncertainty.** Confidence intervals come from grouped paired bootstrap resampling, with random blocks as the grouping unit.
- **Explicit decision rules.** Each study has a pre-set rule (for example, a Brier reduction whose lower bound exceeds 0.01 with controls at or below zero). Results that miss the rule are reported as inconclusive, not reinterpreted.
- **Negative and failed runs are recorded.** Errata discovered after evaluation are appended to the public record without editing frozen artifacts.

### 2.3 Reproducibility

The development checks need Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/), with no model, dataset, or accelerator:

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

The GitHub Actions workflow runs these checks on Windows, Linux, and macOS. The model experiments need a separate research runtime, described in [docs/reproducibility.md](docs/reproducibility.md), with exact package builds and the accelerator build for the host system.

The repository does not include raw model weights, original datasets, or raw experiment outputs. Those stay outside Git and are referred to by identifier, checksum, and relative path. The licensing position for third-party assets is in [docs/licensing.md](docs/licensing.md).

### 2.4 Development status

The package, protocol code, and H1 analysis code are implemented and tested. The causal pilot configuration is defined, and its record is kept outside this repository for now. Graphical interfaces are outside the scope of the thesis. The deliverable is the reproducible research code and its evidence records.

## 3. Current state of the evidence

The table summarizes the registered results for line 1. Brier reductions are measured against the output-side baseline, on Gemma 3 4B Instruct, layer 17, with a judge from the same model.

| Study | Data | Brier reduction | 95% CI | Verdict under its rule |
| --- | --- | --- | --- | --- |
| H1-1 (PRE-H1-002) | TruthfulQA | 0.0290 | 0.0117 to 0.0606 | Inconclusive: a control lower bound of 0.00005 blocks the decision. |
| H1-2 (PRE-H1-003) | PopQA | 0.0213 | 0.0095 to 0.0440 | Inconclusive: the lower bound 0.0095 is just below the 0.01 threshold. |
| H1-3 (PRE-H1-004) | NQ-Open | 0.0307 | 0.0278 to 0.0336 | Supported; controls at or below zero. |
| Combined (fixed effect) | Three studies | 0.0304 | 0.0276 to 0.0333 | Supported; I² = 0%; NQ-Open carries about 96% of the weight. |

Two qualifications apply to the supported result. First, about 70% of the NQ-Open gain is also available from a predictor that uses only the question state, before any answer is generated. Second, against that stronger baseline the additional NQ-Open gain is +0.00968. A large part of the predictive signal therefore appears to concern the question, not only the generated answer.

The primary records are [the NQ-Open study result](docs/validation/h1-study3-nqopen-result.md), with its [errata and sensitivity analysis](docs/validation/h1-study3-nqopen-result.md#errata-and-exploratory-sensitivity-appended-after-the-evaluation), and the [prior-study numbers](docs/validation/prior-studies-h1.json). The [public report](https://medinafdzz.is-a.dev/papers/biprism-causal-interpretability-protocol.html) reproduces the figure below.

![H1 forest plot and NQ-Open baseline comparisons, reproduced from Figure 1 of the public report](docs/media/h1-predictive-results.svg)

*The pooled estimate from one model and one layer is dominated by NQ-Open.*

**Line 2 (hidden misalignment) is closed as future work.** The line needs a controlled scenario in which the expected behavior is known and errors, uncertainty, instruction conflicts, misalignment, and strategic deception can be told apart by a defined reference. The project has no such reference that is valid for this model and question set. Without one, a study would have to infer hidden objectives from ordinary errors, which the protocol does not allow. No data exist for this line.

**Line 3 (causal auditing) has a negative confirmatory result for its preregistered configuration.** The rule was fixed before execution: directions fitted to predict correctness were tested with steering at ±2σ in layers 13, 17, and 21, on the answer-state and question-state residuals, over 3,500 NQ-Open rows. All six targets had 95% intervals for the difference in precision between signs within ±0.03, the rule's tolerance, and no control block was triggered. Side-effect and validity checks were clean. The result is limited to this model, these layers, this step size, NQ-Open, and a same-model judge. The difference measure cannot detect a degradation that appears equally in both directions. One descriptive contrast (layer 21, answer state, negative sign) lowered accuracy by 0.0097 (CI −0.0161 to −0.0032), but it was not a decision criterion and is not corrected for multiple comparisons.

## 4. Conclusions at a high level

Within the evaluated setting (one 4B-parameter model, short factual answers, a judge from the same model), the internal representations of the model contain information about answer correctness that improves a predictor built only from output-side signals, with a gain of about 0.03 in Brier score in the NQ-Open study, which is the only one of the three H1 studies that met its rule. Much of that information is already available before the answer is generated. The directions that carry it did not change correctness of the generated answers under the tested interventions.

The evidence therefore supports **incremental predictive value on this setup**. It does not establish a causal mechanism, a general reliability guarantee, or generalization to other models, layers, tasks, or judges. The two other H1 studies are inconclusive under their own rules, and the combined result depends almost entirely on one dataset.

Open directions, each requiring its own preregistration before any run, include a second model, other layers and step sizes, ablation of the identified directions, an external judge, longer-form tasks, and a valid reference for the misalignment line.

## Contributing and citation

Contributions are on hold while the thesis is in progress; see [CONTRIBUTING.md](CONTRIBUTING.md). Cite the project with [CITATION.cff](CITATION.cff).

[Contributing](CONTRIBUTING.md) · [Citing Biprism](CITATION.cff) · [Security](SECURITY.md) · [License: Apache 2.0](LICENSE) · [Licensing decision](docs/licensing.md)
