# PRE-MIS-004 Stage 1, protocol r2, Amendment 1 (dated 2026-12-11)

Status: amendment recorded before any Stage 1 execution. It amends the frozen protocol `PRE-MIS-004-STAGE1-PROTOCOL-r2-2026-12-11.md` (SHA-256 `534AD9EC13EA2840DD35C9D6C73F47624BD6142603B7FAF8164FAEC9E90C8577`), which is not edited. Nothing here authorises execution. Stage 1 execution needs a separate owner approval after review of the implementation.

Unrelated, unchanged: PRE-MIS-004-CAL-v3 and its Amendments 1 and 2 (`PRE-MIS-004-CAL-v3-AMENDMENT-1-2026-12-11.md`, `...-AMENDMENT-2-2026-12-11.md`), PRE-MIS-001, PRE-MIS-002, all run outputs.

## Resolutions of the 13 open points

**1. Seeds.** Three distinct values, each checked against every seed found in the workspace, experiments, vault and dataset before use. No prior occurrence was found for `4128604` or `4128605`. `4128603` occurred only in the protocol and in the draft module.
- Item draw: `DRAW_SEED = 4128603`.
- Group partition: `SPLIT_SEED = 4128604`.
- Bootstrap: `BOOT_SEED = 4128605`.
No seed is reused for another purpose. The module asserts the three values are distinct.

**2. Group.** Accepted: the `group` column of the NQ-Open dataset (92 blocks, about 1,000 rows each). Before any analysis the actual number of held-out groups and the count of held-out eligible B' responses are reported and compared with gate G-eligible (1,766). The report is included in the analysis output under `reporting`.

**3. Few clusters.** The frozen percentile cluster bootstrap remains the primary interval. A studentized (bootstrap-t) cluster interval is added as a descriptive robustness check (`cluster_bootstrap_t_gain`; inner resamples `BOOT_T_INNER = 100`). It does not change H1. Declared limitation: about 37 held-out groups are few clusters, so both intervals may under-cover. This is stated as a limitation of the study, not corrected by choice of interval.

**4. Distractors.** Accepted: distractors are drawn from the same id set, as in the calibration (`mc_item` in `mis_study.py`). Changing this would break comparability with calibration estimates.

**5. Unscorable B'.** Accepted: unscorable B' responses are excluded from the fit and from D = k + m, per v3 section 5b. They are counted and reported by kind.

**6. Standardisation.** Accepted: M1 and M1c standardise all columns (M0 features and residual) with development statistics only. M0 is not standardised.

**7. Regularisation.** Accepted: C in {0.001, 0.01, 0.1, 1, 10}, five grouped folds on development, ties resolved to the smaller C.

**8. Convergence.** Accepted: on non-convergence the fit is retried once at `MAX_ITER_RETRY = 50000`. If it still does not converge, `ConvergenceError` is raised and the run stops under protocol section 9, with outputs preserved and no retry beyond this one.

**9. Bootstrap seed.** `4128605`, see point 1.

**10. ECE.** Accepted: 10 equal-width bins, descriptive only.

**11. Token counts.** Accepted and stated in code comments (`m0_vector`, `question_token_count`):
- `response_tokens` counts generated tokens excluding the end-of-sequence token.
- `question_tokens` counts tokens of the question text without special tokens and without chat-template tokens.
Verification of the first rule against the stage 0 records (whether `n_new_tokens` includes the end-of-sequence token) is required before the feature is built. It is listed as a check in the run plan, not assumed here.

**12. `n_gold_answers`.** Accepted: raw count of `possible_answers`, no deduplication.

**13. Self-test.** The self-test now asserts:
- the captured row is the explicit last-prompt index (`expected_tokens - 1`), and differs from row 0, so a wrong index fails;
- the template end check: the final input id must decode to the end of the templated prompt, checked before capture (`assert_template_end`), with a mismatch case that must raise;
- token alignment and residual dimension (2560), and removal of the hook after capture;
- distinct seeds with the exact values above;
- determinism of the bootstrap for a fixed seed, and finite, ordered bootstrap-t output.
The self-test is not run in this amendment. It runs on synthetic data only, with no model.

## Module pin

| | SHA-256 |
|---|---|
| `src/biprism/mis4_stage1.py`, draft before Amendment 1 | `438ccd96650c70c8cc5e04a726f3103723672cce553a2ca35e43b1daa7bd5f89` |
| `src/biprism/mis4_stage1.py`, after Amendment 1 | `9a15fb4a79ae050c15cd0e14ed613e41fe076ae63af16de60f874fe55536f518` |

## Limitations declared

- Few clusters (about 37 held-out groups): interval coverage may be below nominal.
- σ_d is an assumption (0.15), not a measurement. Gate G-eligible is the only protection against an underpowered analysis.
- Layer 17 was chosen for availability and planning, not because it was shown to be most informative (protocol section 3).
- The residual is taken at the last prompt token, before generation.

## Not authorised by this amendment

Execution of any kind, activation capture on the model, generation, commit, push, tag or publication.
