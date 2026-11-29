# Reproducibility

## Development environment

Biprism uses Python 3.12 for the current development baseline. `uv.lock` resolves the development dependencies across operating systems. Use `uv sync --locked` to reproduce the environment and keep the project’s `.venv` separate from existing activated research environments. The GitHub Actions workflow pins its actions and uv version. These checks cover installation, formatting, linting, package import, and distribution builds.

## Research runtime

Provision the research runtime separately when a protocol is ready to run. Record exact package builds and use the vendor source for the chosen accelerator. In the thesis workspace, the existing environment launchers and locks under `TFM/environments/` are the source of truth for those local installations. In particular, preserve the validated Windows AMD PyTorch build and use the TFM constraints for optional packages.

| Runtime | Intended use |
| --- | --- |
| CPU | Development checks on Windows, Linux, and macOS. Check resource requirements before attempting inference. |
| CUDA | NVIDIA systems on Windows or Linux with compatible drivers and framework builds. |
| ROCm | AMD systems with a compatible GPU, driver, and platform-specific framework build. The thesis desktop was checked separately on Windows. |
| MPS | Apple Silicon macOS when the required operations are supported. |

CUDA, ROCm, and MPS are possible research targets. The Biprism workflow uses CPU runners, and their results do not validate accelerator support or model capacity.

## What to record for a run

- Run ID, status, date, commit, and exact command or versioned configuration.
- Model and tokenizer revision, dataset version and split, artifact checksums when available, and random seeds.
- OS, device, driver and backend versions, framework build, precision, and hardware limits.
- Hypothesis, evaluation criteria, controls, intervention details if applicable, and deviations from the plan.
- Observed outcome, uncertainty, and relevant failures or negative results. Link the run record to logs and artifacts using relative paths.

Keep local weights, original datasets, experiment outputs, and credentials outside the checkout. Keep code, tests, portable configuration, and reproduction instructions in the repository. Check separate terms before distributing any third-party asset.
