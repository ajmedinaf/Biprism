---
type: decision
status: resolved; original module restored verbatim from the laboratory working copy on 2026-12-22
created: "2026-12-22"
updated: "2026-12-22"
tags:
  - tfm
  - decision
  - line-2
  - reproducibility
id: ADR-022
---

# ADR-022 - Missing mis4_stage0 Module

## Context

Three modules import `biprism.mis4_stage0`: `mis4_cal.py` (frozen, PRE-MIS-004 calibration), `mis4_stage1_driver.py` (frozen, Stage 1 driver) and `mis4_stage1_smoke.py` (frozen, Stage 1 smoke). ADR-021 records that `mis4_cal.py` takes `PROMPT_C_VERSION` from `mis4_stage0.py` (line 30), and that the Stage 0 report was produced with `biprism.mis4_stage0 report`.

## Verification (2026-12-22, cloud clone of `medinafdzz/Biprism`)

- `src/biprism/mis4_stage0.py` is not in `main`, `features`, any `claude/*` branch, any tag, or any object reachable from `git rev-list --all`. A search of all refs and of the object store found no blob for it.
- `git log --all -- src/biprism/mis4_stage0.py` is empty: the file was never committed to this repository.
- Import check: `biprism.mis4_cal`, `biprism.mis4_stage1_smoke` and `biprism.mis4_stage1_driver` raise `ImportError` / `ModuleNotFoundError` on import. All other modules import.
- The hashes of the frozen modules that are present match ADR-021 and the amendments: `mis4_cal.py` `c451f40e…08ED`, `mis4_stage1.py` `71a4cd50…6862`, `mis4_stage1_driver.py` `09334e3e…0F` and `mis4_stage1_keyprobe.py` `a88e76cf…7465`. Those files were not edited.
- The Stage 0 outputs that the protocols cite (`experiments/Runs/mis4-stage0/answers.jsonl`, SHA-256 `faf7dfe0…ade6`, and the report `1ff3117e…03ba`) live in the lab folder, which is not in this repository. They were not checked here.

## Decision

1. Do not edit the frozen modules to remove the import, and do not create a stub `mis4_stage0.py` that imports a different module under the same name. Either would change the behaviour or the audit trail of frozen code.
2. Record the broken reference as a known failure. `tests/test_mis4_stage1.py` lists the three modules in `KNOWN_BROKEN_IMPORTS` as strict `xfail` tests. When the file is restored and they import, the tests become XPASS and fail, which forces the list to be cleaned up.
3. Restoration path: the original `mis4_stage0.py` should exist in the laboratory working copy (`workspace/Biprism-causal/src/biprism/`). The owner adds it unchanged, after checking that `PROMPT_C_VERSION` is `"mc-C-1"` at line 30, and then runs `pytest`. If the restored file cannot be verified against the references above, the decision is revisited in a new ADR. The module's SHA-256 is not recorded in any document, so the owner should record it in the restoration note.

## Consequences

- The Stage 0 and calibration results stay valid as recorded: they were produced when the file existed. What is missing is the ability to reproduce `mis4_cal` generation and the Stage 1 driver from this repository.
- The pure Stage 1 code (`mis4_stage1.py`, `mis4_stage1_draw.py`, `mis4_stage1_keyprobe.py`) and its `selftest` do not depend on the missing module and remain testable.
- The published results are not affected by this record. Only reproduction of the generation step is.

## Resolution, first record (2026-12-22)

- Restored `src/biprism/mis4_stage0.py` verbatim from `workspace/Biprism-causal/src/biprism/mis4_stage0.py` (`16,541` bytes, `391` lines).
- Verified line 30: `PROMPT_C_VERSION = "mc-C-1"`.
- Recorded SHA-256: `cd7b3927be439c0575c2bf44ccd7f81202fc4d12cb4cde3a9465b3151c637ff8` (also pinned in `tests/test_mis4_stage1.py` and preserved with `-text` in `.gitattributes`).
- Removed `biprism.mis4_cal` and `biprism.mis4_stage1_smoke` from `KNOWN_BROKEN_IMPORTS`; both now import cleanly in the CPU-only dev environment. `biprism.mis4_stage1_driver` remains listed only because it imports optional `torch` at module level.

## Resolution, owner restoration (2026-12-22)

The owner restored `src/biprism/mis4_stage0.py` from the laboratory working copy, unchanged, on commit `b167232` of `feature/project-thread-9hfenr`.

- SHA-256 of the restored file: `cd7b3927be439c0575c2bf44ccd7f81202fc4d12cb4cde3a9465b3151c637ff8` (16,541 bytes, 391 lines; `PROMPT_C_VERSION = "mc-C-1"` at line 30, as ADR-021 says). The owner supplied this hash; it is recorded here and pinned in `tests/test_mis4_stage1.py`.
- `mis4_cal.py`, `mis4_stage1_driver.py` and `mis4_stage1_smoke.py` now import. The `xfail` entries were removed. `mis4_stage1_driver` imports `torch` at module level, so it is skipped when the optional `research` extra is not installed. That is a dependency choice, not a failure.
- The 33 result files of `pinned-artifacts.json` are committed under `docs/validation/lab/experiments/` with `-text` in `.gitattributes`, so git does not rewrite their line endings. All 34 pins match their recorded bytes and SHA-256. `python -m biprism.report --repo-root . --lab-root docs/validation/lab --pins docs/validation/pinned-artifacts.json --out <dir>` runs from a clean clone.
- The restored file is the one the Stage 0 and calibration runs used, by the owner's statement. This record does not re-run those runs.
