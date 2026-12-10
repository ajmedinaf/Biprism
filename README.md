<img src="docs/media/biprism-mark.svg" alt="Biprism optical mark" width="96" align="right">

# MSc thesis in progress: testing whether LLM activations improve answer-correctness prediction beyond behavioral baselines.

Biprism is the research code and validation record for my MSc thesis in artificial intelligence.

## Completed: preregistered H1 predictive studies

Across TruthfulQA, PopQA, and NQ-Open, H1 compared an output-side predictor with the same predictor augmented by a layer-17 activation readout. The pooled Brier reduction was **+0.03043 against the output-side baseline**, measured on **one model and one layer**, with **NQ-Open contributing about 96% of the pooled weight**. Against the strongest baseline, which adds question state, the additional gain on **NQ-Open was +0.00968**. These are predictive results only. See the [registered result](docs/validation/h1-study3-nqopen-result.md) and [public report](https://medinafdzz.is-a.dev/papers/biprism-causal-interpretability-protocol.html).

**[Public errata and post-hoc sensitivity analysis](docs/validation/h1-study3-nqopen-result.md#errata-and-exploratory-sensitivity-appended-after-the-evaluation).** The errata were appended after evaluation without editing the frozen artifacts.

![H1 forest plot and NQ-Open baseline comparisons, reproduced from Figure 1 of the public report](docs/media/h1-predictive-results.svg)

*The pooled estimate from one model and one layer is dominated by NQ-Open, which contributes about 96% of the weight.*

## In progress: causal intervention pilot

The [exploratory pilot configuration](configs/causal_pilot_1.toml) defines interventions and controls on development data. **There are no causal results yet.** The completed H1 studies measure prediction, not what changes when activations are intervened on.

## What you can reproduce

The [research code](src/biprism/), [tests](tests/), [frozen study settings](docs/validation/), and [pilot configuration](configs/causal_pilot_1.toml) are included. Run the development checks with Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/), without a model or accelerator:

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

The repository does not include raw model weights, original datasets, or raw experiment artifacts. To rerun the model experiments, bring those inputs and provision the separate [research runtime](docs/reproducibility.md).

[Contributing](CONTRIBUTING.md) · [Citing Biprism](CITATION.cff) · [Security](SECURITY.md) · [License: Apache 2.0](LICENSE)
