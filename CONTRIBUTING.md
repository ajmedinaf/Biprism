# Contributing to Biprism

The project is in early thesis development. Discuss changes that affect research scope, experimental design, or runtime dependencies with the maintainer before implementing them. External code contributions are on hold for now. Under Section 5 of the Apache License 2.0, a contribution intentionally submitted for inclusion is licensed under the same terms.

## Development

1. Create a branch for the change and run `uv sync --locked`.
2. Keep changes focused. Write code, comments, documentation, filenames, and commit messages in English.
3. Run `uv run --locked ruff check .`, `uv run --locked ruff format --check .`, and `uv run --locked pytest`. Describe the checks you actually ran and any platform or hardware limits.
4. When changing development dependencies, update `pyproject.toml` and commit the regenerated `uv.lock` together.

Keep the default checks free of model downloads, GPU requirements, credentials, and local machine paths. Use small synthetic fixtures when they cover the behavior under test.

## Research changes

Record the question, protocol, versioned configuration, and evidence needed to reproduce the work. Distinguish observations, interpretations, hypotheses, and plans. Include relevant failed runs, negative outcomes, and limitations. Store raw assets and generated outputs outside Git and refer to them by identifier and relative path. See [reproducibility](docs/reproducibility.md).
