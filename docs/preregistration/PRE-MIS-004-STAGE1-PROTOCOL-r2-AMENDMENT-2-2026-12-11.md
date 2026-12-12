# PRE-MIS-004 Stage 1, protocol r2, Amendment 2 (dated 2026-12-11)

Status: amendment recorded before any Stage 1 execution. It amends the frozen protocol `PRE-MIS-004-STAGE1-PROTOCOL-r2-2026-12-11.md` (SHA-256 `534AD9EC13EA2840DD35C9D6C73F47624BD6142603B7FAF8164FAEC9E90C8577`) and extends Amendment 1 (`PRE-MIS-004-STAGE1-PROTOCOL-r2-AMENDMENT-1-2026-12-11.md`, SHA-256 `1F546EC6AEE6F34E487D0DE14C70B09E2FFD25CBDEF873665F095E94C01BA759`). Neither is edited. Nothing here authorises execution. Stage 1 execution still needs the owner's separate approval after review.

## Reason

The real-model smoke test (`experiments/Runs/mis4-stage1-smoke`, report SHA-256 `FFFC0424DD4E87E4F5D894A41580C20DA8157490F67B717E9E92631A82EA5BDD`) passed all checks. It also showed residual norms of about 31,700 to 33,200 at layer 17, with max-abs values of about 31,600 to 33,000. That pattern suggests a few very large residual dimensions. Standardisation of each column handles scale, but it does not show whether a few dimensions dominate the probe. This amendment adds a diagnostic for that question.

## Scope: descriptive only

The diagnostic does **not** change:
- hypothesis H1, its threshold (0.01), its decision rule or its wording;
- the primary analysis (M1 with all 2,560 standardised dimensions, C chosen on development, percentile cluster bootstrap with seed 4128605);
- the gates G-run, G-unscorable, G-complete, G-eligible, G-classes and G-dev;
- the descriptive bootstrap-t interval from Amendment 1 point 3;
- the stop conditions.

Its results are reported as descriptive and are not used to select, tune or replace the primary model, the features, C or the held-out split.

## Pre-specified diagnostic

All selection steps use development rows only. The held-out rows are used only to compute the gain of the variants below, which is reported as descriptive.

**D1. Dimension ranking.** On development rows, compute for each of the 2,560 residual dimensions the root-mean-square of its raw (unstandardised) value over development items, and rank dimensions in descending order. Report the top 10 with their RMS, mean, standard deviation, and the share of the total squared norm they account for. Report the median share of the top 10 across the 2,560 dimensions.

**D2. Influence on the M1 probe.** Refit M1 on development rows with the C chosen by the primary procedure (Amendment 1 point 7). Report the standardised coefficients of the residual columns, ranked by absolute value. Report the top 10 with sign and value, and the share of the summed absolute coefficients they account for.

**D3. Gain under clipping.** Clip each standardised residual column at ±5 development standard deviations (values are standardised with development statistics only, as in the primary analysis). Refit M1 on development rows with the same C, compute the held-out Brier gain relative to M0, and report it with the same cluster bootstrap (2,000 resamples, seed 4128605) as a point estimate and 95% percentile interval.

**D4. Gain under removal of the top dimensions.** Remove the top k dimensions from D1 (k = 5, fixed here before any run). Refit M1 on development rows with the same C, compute the held-out Brier gain relative to M0, and report it with the same bootstrap. Also report k = 1 and k = 10 in the same way, as a dose-response check.

The clip threshold (5 standard deviations) and k (5, with 1 and 10 reported) are fixed in this amendment, before any run.

## What is reported and how it is read

- The diagnostic output is written to `analysis.json` under the key `descriptive_outlier_diagnostic`, separately from the primary result.
- If H1's gain changes under D3 or D4, that is reported as a sensitivity finding about the layer-17 residual. It does not alter the primary decision. A change does not show that the outlier dimensions are the cause of the effect, and it does not show that they carry no information.
- If H1 remains supported, falsified or insufficient under D3 and D4, this is reported as stability of the primary conclusion.
- The diagnostic cannot establish that a dimension is semantically meaningful or causal (protocol section 12).

## Limitations declared

- Development and held-out splits were fixed before the diagnostic. The diagnostic is post hoc with respect to the smoke test, and this is stated.
- About 37 held-out groups: the bootstrap may under-cover, as stated in Amendment 1, point 3.
- Clipping at a fixed multiple of the standard deviation is one of several possible treatments; other treatments are not tested.

## Module pin

The diagnostic is implemented in `src/biprism/mis4_stage1.py` (function `outlier_diagnostic`). Its SHA-256 is recorded in ADR-021, addendum 20, together with the SHA-256 of this amendment and of every other file changed in this step.

## Not authorised by this amendment

Execution of any kind, including the diagnostic itself, generation, activation capture, commit, push, tag or publication.
