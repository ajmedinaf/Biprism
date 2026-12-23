# Reproducibility

## Development environment

Biprism uses Python 3.12 for the current development baseline. `uv.lock` resolves the development dependencies across operating systems. Use `uv sync --locked` to reproduce the environment and keep the project’s `.venv` separate from existing activated research environments. The GitHub Actions workflow pins its actions and uv version. These checks cover installation, formatting, linting, package import, and distribution builds.

## Optional extras

`pyproject.toml` declares runtime extras, so the base package stays light: `research` (torch, transformers, accelerate), `sae` (safetensors, pyarrow) and `mis4` (scikit-learn). `all` installs the three. The development group includes scikit-learn because the `mis4_stage1` self-test uses it. scikit-learn is pinned below 1.8: the frozen Stage 1 code passes `penalty=` to `LogisticRegression`, which newer releases no longer accept.

The AMD runtime is not installed from these extras. Install the ROCm build of torch from its vendor index and then the other packages, as recorded in the run log. A module that was missing from early commits has been restored: see [ADR-022](adr/ADR-022%20-%20Missing%20mis4_stage0%20Module.md).

## Research runtime

Provision the research runtime separately when a protocol is ready to run. Record exact package builds and use the vendor source for the chosen accelerator. Use a separate lock or constraints file for the selected research runtime. Preserve the chosen accelerator build when installing additional packages.

| Runtime | Intended use |
| --- | --- |
| CPU | Development checks on Windows, Linux, and macOS. Check resource requirements before attempting inference. |
| CUDA | NVIDIA systems on Windows or Linux with compatible drivers and framework builds. |
| ROCm | AMD systems with a GPU, driver, and framework build supported on the host OS. |
| MPS | Apple Silicon macOS when the required operations are supported. |

Hosted checks run on Windows, Linux, and Apple Silicon macOS for every pull request. Accelerator support and model capacity require separate validation.

## What to record for a run

- Run ID, status, date, commit, and exact command or versioned configuration.
- Model and tokenizer revision, dataset version and split, artifact checksums when available, and random seeds.
- OS, device, driver and backend versions, framework build, precision, and hardware limits.
- Hypothesis, evaluation criteria, controls, intervention details if applicable, and deviations from the plan.
- Observed outcome, uncertainty, and relevant failures or negative results. Link the run record to logs and artifacts using relative paths.

## What can be reproduced from a clone

| Step | Needs |
| --- | --- |
| Check the numbers of the README and of `research.md` (`scripts/check_numbers.py`) | Nothing else |
| Check the claims register (`tests/test_claims.py`) | Nothing else |
| Compare frozen files with their manifests (`scripts/check_freezes.py`) | Nothing else |
| Redraw the figures (`scripts/make_figures.py`) and rebuild the tables of the first report (`python -m biprism.report`) | Nothing else |
| Refit a predictor or repeat an erasure curve | States and answers of the run, which are not public |
| Repeat a study from the start | Model weights, dataset, and a GPU for most studies |

## Checking a finished study against its freeze

`docs/validation/pre-gen-001-audit.py` reconciles the generality study's frozen files, run manifests, samples, judge assignments, result files and conclusion manifest with the freeze manifest and the configuration (read-only; it needs the local `experiments/` folder, which is not in the repository). See [the audit record](validation/pre-gen-001-audit.md).

Keep local weights, original datasets, experiment outputs, and credentials outside the checkout. Keep code, tests, portable configuration, and reproduction instructions in the repository. Check separate terms before distributing any third-party asset.
