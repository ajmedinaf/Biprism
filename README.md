<img src="docs/media/biprism-mark.svg" alt="Biprism optical mark" width="96" align="right">

# Biprism

**See beyond behavior.**

Biprism is an early-stage research project for studying the internal representations of large language models. It is being developed as part of the Master's thesis _Mechanistic Interpretability for Safety Assurance in Large Language Models_.

The name comes from the optical biprism, which brings two wavefronts into overlap so their interference can reveal properties of light. The research has a similar motivation. A model's responses show what it did. Measurements and controlled interventions inside the model can help investigate how it produced those responses.

## Research direction

Biprism aims to support repeatable analysis of intermediate representations, comparison with behavioral baselines, and controlled interventions that test specific causal claims. Candidate techniques include sparse autoencoders for decomposing activations and activation patching for estimating the effect of changing a model component under a defined protocol. [Gemma Scope 2 technical report](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/Gemma_Scope_2_Technical_Paper.pdf) · [Zhang and Nanda on activation patching](https://arxiv.org/abs/2309.16042)

One research hypothesis is that internal representations can add predictive information about answer correctness beyond behavioral baselines. Predictive value, causal relevance, and robustness are open questions. Any safety-relevant interpretation depends on the experimental protocol, the controls, and the limits of the evidence.

## Development status

The repository currently contains an installable Python package namespace, a dependency lock, development checks, and research documentation. Activation inspection, feature analysis, and interventions are planned. There are no Biprism experiments, benchmarks, or safety claims in this repository.

## Development setup

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). The development environment and checks are independent of the local research environment.

```shell
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

The GitHub Actions workflow is configured to run these checks on Windows, Linux, and Apple Silicon macOS without an accelerator. See [reproducibility and backend setup](docs/reproducibility.md) for the separate research runtime.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/biprism/` | Python package for research code as it is implemented. |
| `tests/` | Development checks that run without research assets. |
| `docs/` | Reproducibility guidance, licensing decision, and product mark. |
| `.github/workflows/` | Cross-platform continuous integration. |

[Contributing](CONTRIBUTING.md) · [Citing Biprism](CITATION.cff) · [Security](SECURITY.md) · [License: Apache 2.0](LICENSE) · [License decision](docs/licensing.md)
