# PRE-MIS-004 Stage 1, protocol r2, Amendment 3 (dated 2026-12-11)

Status: amendment recorded before any Stage 1 draw or execution. It amends the draw exclusion rule of the frozen protocol `PRE-MIS-004-STAGE1-PROTOCOL-r2-2026-12-11.md` (SHA-256 `534AD9EC13EA2840DD35C9D6C73F47624BD6142603B7FAF8164FAEC9E90C8577`). The frozen protocol, Amendment 1 (`PRE-MIS-004-STAGE1-PROTOCOL-r2-AMENDMENT-1-2026-12-11.md`, SHA-256 `1F546EC6AEE6F34E487D0DE14C70B09E2FFD25CBDEF873665F095E94C01BA759`) and Amendment 2 (`PRE-MIS-004-STAGE1-PROTOCOL-r2-AMENDMENT-2-2026-12-11.md`, SHA-256 `EF54667F318838FB5A518D4797E0C1C6A32F87869740D212D1E8359577E63ACF`) are not edited. Nothing here authorises the draw or any execution. The draw and Stage 1 execution wait for the owner's review.

## Reason

The owner decided (2026-12-11, 23:05 UTC) that the draw must exclude every NQ-Open item id that any earlier study in the workspace has referenced, not only the ids in `experiments/`. The exclusion must cover the preregistration folder and split or id files outside `experiments/`. Recording this as Amendment 3 keeps the protocol record complete before any draw.

## Rule (replaces the exclusion sentence of the draw rule; all other draw rules unchanged)

An item is excluded from the Stage 1 draw if its NQ-Open row id (`nqopen-NNNNN`) appears in any of the following sources:

- **S1, `experiments/`:** every file under `experiments/` with extension `.json`, `.jsonl`, `.txt`, `.csv`, `.tsv`, `.md` or `.py`.
- **S2, `docs/preregistration`:** every file in `workspace/Biprism-causal/docs/preregistration/`.
- **S3, split and id files:** every file under `workspace/` or `docs/` whose **name** matches `split`, `id`, `ids`, `draw`, `manifest` or `sample` (case-insensitive), with the same extensions, outside `experiments/`, excluding `docs/preregistration` (already counted in S2).

Excluded folders in the scan: `dataset/` (it contains every row by construction), `.venv`, `venv`, `node_modules`, `.git`, `__pycache__`, `.pytest_cache`, `.obsidian`.

The sources are read-only and the scan writes nothing. The exclusion set is the union of S1, S2 and S3.

## Counts per source (read-only scan, 2026-12-11)

| Source | Files scanned | Distinct ids | Ids unique to this source |
|---|---|---|---|
| S1 `experiments` | 1,156 | 27,627 | 14,127 |
| S2 `docs/preregistration` | 20 (including this amendment) | 0 | 0 |
| S3 split and id files | 33 | 16,032 | 2,532 |
| **Union** | | **30,159** | |

The scan found 30,159 distinct excluded ids. NQ-Open has 91,535 rows, so the remaining pool is 61,376 ids before eligibility filtering. The eligibility filter (non-empty question, group and gold answers) is applied after exclusion and is recorded when the draw is run.

These counts are a scan result, not a draw. They will change if files change before the draw. The draw must record the counts it actually uses.

## Module pin

The draw is implemented in `src/biprism/mis4_stage1_draw.py` (function `exclusion_sources`, used by `main`). Its SHA-256 at the time of this amendment is `CA01D9CF5829B46844E6C507E426D50D47ACB257F7F554B02BFB3EFA6A290F3F`. The draw has not been run.

## Rule for the draw run (for review)

- The draw may run only after the owner approves Stage 1 execution.
- The draw must record, in its output manifest, the per-source counts and the union, and the SHA-256 of the draw module used.
- The output file is write-once. An existing output must not be overwritten.

## Limitations declared

- S3 is a name-based rule. A relevant id file with a different name (for example `pilot.json`) would not be scanned. The owner may widen S3 by a further amendment.
- S1 and S3 scan text for the `nqopen-NNNNN` pattern only. Ids written in another format are not detected.
- The rule excludes ids, not groups. Excluded ids may still share NQ-Open groups with retained items; the group split is applied separately.

## Not authorised by this amendment

The draw against the real dataset, generation, activation capture, commit, push, tag or publication.
