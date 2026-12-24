# Errata

Corrections found in the closing audit of 2026-12-23. Frozen protocols and result files were not edited. No verdict changes under its own rule; two are now read differently (items 1 and 2).

| # | What was said | What is correct |
| --- | --- | --- |
| 1 | The README said that all rules were frozen before the evaluation data were seen. `CITATION.cff` said the same of everything here | Not shown for PRE-MIS-004. Protocol revision 2, its three amendments and the Stage 1 result first appear in one commit (`1315673`). The date of the freeze rests on the owner's notes in ADR-021. Its calibration protocol was first committed after the run too. Other studies have weaker or stronger evidence: see the [freeze audit](validation/freeze-audit.md) |
| 2 | Line 2 Stage 1 was presented as a main result | The neutral-prompt answer and the instructed answer determine its outcome completely. The protocol noted that the key position would determine the outcome, but not that the eligibility rule gives the key away. Checked on Qwen3-4B in [`mis7-lookup-rival.json`](validation/mis7-lookup-rival.json); true by construction on Gemma. The result is now secondary |
| 3 | "The behavioural baseline is not weak" (Line 2, previous narrative) | It is weak: four simple facts as six features, without token probabilities, AUROC 0.635 |
| 4 | Gemma 3 1B IT was "not supported" in Line 1 | Inconclusive. The gain is 0.0234, but the shuffled-label control has a lower bound of 0.0002, above zero |
| 5 | Steering changed "29% to 51%" of answers | 30% to 51% in the stored result |
| 6 | The previous narrative listed stronger black-box baselines as an open question | Tested in PRE-MIS-006: self-consistency and semantic entropy. P(True) was open until 2026-12-24, when a [descriptive analysis](validation/mis6-line1-scores.md) added it. A preregistered test on Gemma is still open |
| 7 | The closure report of 2026-12-22 lists the laboratory result files and `mis4_stage0.py` as missing, and Line 2 Stage 2 as not executed | The files were added in `b167232`. Stage 2 was run: cannot be established |
| 8 | The reproducibility guide said that hosted checks were pending | They run on Linux, Windows and macOS for every pull request |
| 9 | The 150 labels of the PRE-MIS-004 parser check were an open point | The author confirmed on 2026-12-23 that they made them. See [label provenance](validation/label-provenance.md) |

## Differences between frozen files and their manifests

`scripts/check_freezes.py` compares every pinned file that is in the repository. All match except these, which are explained:

| File | Manifest | Reason |
| --- | --- | --- |
| `pre-gen-001-draw.json` | PRE-GEN-001, PRE-MIS-001, PRE-MIS-002 | The hash was taken on Windows with CRLF line endings. The CRLF version matches |
| `PRE-MIS-001.md` | PRE-MIS-001 | It matches at the freeze (`48f5a23`). Dated deviations and the outcome were appended in `043b8d5` |
| `mis6_judge.py` | PRE-MIS-006, judging | A command-line entry point was added after the hash was taken. The judging logic is the same |

## Known gaps that cannot be closed from this repository

- The commit that the PRE-MIS-006 run used is not recorded.
- `docs/licensing.md` still lists a question about university terms. ADR-020 records the owner's statement that this is an independent study. That is a statement, not legal advice.
