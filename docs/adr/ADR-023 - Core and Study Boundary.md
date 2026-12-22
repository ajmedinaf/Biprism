# ADR-023 - Core and Study Boundary

- Status: accepted (2026-12-22), for review by the author.
- Context: Biprism mixed reusable machinery with study protocols in one flat package. Frozen studies cannot be edited, and new models need the machinery without the protocols.
- Decision: move dataset-agnostic modules to `biprism.core` (see `docs/core.md`). Keep study protocols and their frozen modules where they are. Keep `biprism.<name>` as aliases for the moved modules.
- Alternatives considered: a separate package (rejected for now, because it adds release and versioning overhead with one maintainer); copying modules (rejected, because it would duplicate frozen logic).
- Consequences: frozen hashes and manifests do not change, which the tests check. New studies import from `biprism.core`. Judge and the MIS4-6 modules stay outside the core because their hashes are pinned.
- Risks: aliases hide the new location from tools that look for files by path. Mitigated by `tests/test_core_aliases.py`.
