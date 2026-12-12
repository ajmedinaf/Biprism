# PRE-GEN-001 evidence audit (2026-12-11)

Read-only reconciliation of the generality study outputs against the frozen configuration. Script: `docs/validation/pre-gen-001-audit.py` (standard library only, no key file opened or hashed). Run on the author's machine with the freeze commit `34cbadb8` (tag `gen-freeze-1`, local only). The machine-readable report stays outside the repository: `experiments/Results/gen/audit-pre-gen-001.json` (SHA-256 prefix `4cc2afae3c4630ee`).

```shell
python -I docs/validation/pre-gen-001-audit.py <repo> <lab-root> <out.json>
```

## Result of the checks (verified observations)
| Check | Result |
| --- | --- |
| Frozen files against `PRE-GEN-001-freeze.json` | 33 of 33 hashes match (the draw files match as CRLF, as recorded in EXP-020); no tracked frozen file has changed since the tag |
| Run folders | 70 of 70 expected runs exist and agree with the freeze: commit `34cbadb8`, not dirty, tag `gen-freeze-1`, config hash `afc6265a…`, frozen-vector hash, one condition per run, sample equal to the frozen study draw (3,500 rows, same order), answer and J1 files with the same row ids and valid verdicts |
| q16 controls | 14 control runs present; `random1_p` is the valid retry `gen-X-C-q16_random1_p-r2`; the folder killed by the 2026-12-11 02:29 reboot (`Runs-aborted/gen-X-C-q16_random1_p-reboot-0229`) is not referenced by any result file |
| G4 no-op | `gen-g4-causal1-copy` has the same 3,500 answers as `causal1-noop` and its own J1 file |
| Judge assignment | every rejudge log has J1 = cross-model: G4 and G1 answers judged by X, X answers judged by G4 |
| Result files | 12 steering files carry the frozen config hash; every `negative` has its whole 95% interval inside (-0.03, 0.03) and no validity or side-effect problem; every stored point estimate equals the value recomputed from the raw verdict files (matched rows, ambiguous excluded) to 1e-9 |
| Conclusion manifest | all 14 entries point to the file of the right model, claim and judge; the file set is the same as in the 2026-12-10 run |
| Abort records | 4 aborted folders kept (`causal1-a13_target_p-0356`, `causal1-noop-0144`, `gen-X-C-q16_random1_p-reboot-0229`, `gen-dev-G1-popqa-gpu-lost-1152`); none is used |
| Audit label files | the four labelled blind files are listed with size and SHA-256; the KEY files are listed by size only |

Problems found: 0 missing or mismatched artifacts.

## Not covered by this audit
- Bootstrap intervals were not recomputed; the audit checks that labels agree with the stored intervals and that point estimates come from the raw verdicts.
- The predictive result files were checked only for manifest membership, file name and config hash, not recomputed.
- The author's blind labels were not re-read; agreement and kappa are as stored by the analysis.
- The `gen-freeze-1` tag is local; nothing here was pushed.

## Conclusion file
The manifest was valid, so the final summary was regenerated once with the 26-run X files (`conclude-manifest-controls.json` to `conclusion-controls.json`, SHA-256 prefix `3864799e282e5c8f`). The original `conclusion.json` (`02b3e6f0409703b9`) was not touched. Predictive row, causal row, headline and every per-unit entry are identical in both files ("Predictive row: partial; causal row: mixed.").

## Two findings that change how the old summary reads
1. **The q16 control block was only required under J0.** The 2026-12-10 `steer-X-C-j1.json` already listed no target needing controls; only `steer-X-C-j0.json` listed `q16`. Under the primary label J1 the unit verdict did not depend on the controls.
2. **The self-judge of X (J0) is at the ambiguity limit in the no-op itself.** The no-op has 355 ambiguous of 3,500 answers (0.101) under J0 and 38 (0.011) under J1. See the closure report for what this implies.
