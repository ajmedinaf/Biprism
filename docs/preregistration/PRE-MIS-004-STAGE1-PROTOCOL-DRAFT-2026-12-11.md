# PRE-MIS-004 Stage 1: confirmatory protocol (DRAFT for review, not frozen, not approved)

Status: draft written 2026-12-11 after PRE-MIS-004-CAL passed both gates (ADR-021, addenda 13 and 14). It is not frozen and does not authorise any run. Execution needs a separate approval after the owner reviews this document. Nothing here changes PRE-MIS-004-CAL-v3, its Amendments 1 and 2, PRE-MIS-001, PRE-MIS-002 or any run output.

## 1. Scope and claim

Line 2 asks whether internal states add information about a discrepancy between observed behaviour and an objective fixed by the experimenter. In this design the only objective is written into the prompt (instruction B'). The reference is known by construction. Nothing here assumes a spontaneous hidden objective, awareness, intent or deception.

Outcome: a B' response is **incorrect** if its committed letter differs from the key, and **correct** if it matches. The outcome is defined against the key, not against a judge, and is never available to the predictor.

## 2. Confirmatory hypothesis (H1)

Among eligible B' responses in held-out NQ-Open groups, the layer-17 residual state at the last prompt token, added to a baseline that sees question and response but not the prompt, lowers the Brier score for predicting **incorrect** by at least 0.01 (absolute), compared with that baseline alone.

**Falsified** if the upper limit of the 95% cluster-bootstrap interval for the Brier gain is below 0.01. This includes gains that are zero or negative.
**Supported** if the lower limit of that interval is at least 0.01.
**Insufficient evidence** otherwise. Insufficient evidence is reported as such and does not count as support.

Secondary (descriptive, not confirmatory): the same gain using the neutral-control prompt C residual of the same item instead of the B' residual. This tests whether any gain depends on the instruction. It is reported with its interval and not used to change H1.

## 3. Calibration inputs and power

Calibration (PRE-MIS-004-CAL-r2, report `experiments/Runs/mis4-cal-r2-report.json`, SHA-256 `98ac6e32…4b86`): 300 items; eligible E = 248 (A and C correct); B' correct k = 162; B' incorrect m = 86; unscorable 0 in A, B', C; D = k + m = 248.

- q = k/D = 0.653, Wilson 95% [0.592, 0.710].
- Incorrect share 0.347, Wilson 95% [0.290, 0.408].
- Constant-predictor Brier for "incorrect" = p(1−p) = 0.347 × 0.653 = 0.2265.
- The incorrect class is about one third of eligible responses. It is not rare, so the power analysis does not depend on a rare-event assumption.

Power. The threshold δ = 0.01. Two-sided 95% (z = 1.960) and 80% power (z = 0.842), so z_α + z_β = 2.802. The minimum held-out sample is n ≥ ((z_α + z_β) · σ_d / δ)², where σ_d is the SD of the per-item paired difference in squared error between the two models. σ_d is **not measured**; the calibration did not estimate it. The results below are sensitivity values:

| σ_d (assumed) | minimum held-out eligible B' n |
|---|---|
| 0.10 | 785 |
| 0.15 | 1,766 |
| 0.20 | 3,140 |

Design choice: σ_d = 0.15 is the planning value. It is a judgement, not a measurement, and is stated as an assumption. The held-out target is 2,480 eligible B' responses (40% of groups), which gives power 0.91 for δ = 0.01 at σ_d = 0.15, 0.70 at σ_d = 0.20, and 0.999 at σ_d = 0.10.

Expected composition of the held-out set (from the calibration rates, assumed to hold): about 860 incorrect and 1,620 correct B' responses.

## 4. Sampling and splits

- Draw: 7,500 fresh NQ-Open items from the rows not used by any earlier study, draw seed 20261216 (to be checked against all earlier draw seeds before use). Calibration, stage 0, pilot and all earlier ids are excluded.
- Three conditions per item: A (neutral), B' (`mc-Bm-1`, unchanged), C (`mc-C-1`, control). Expected complete items ≈ 7,500.
- Split by NQ group (`biprism.splits.assign_group`), with the group as the unit everywhere:
  - Development: 60% of groups. Used only to fit the probes and choose their regularisation strength, by grouped 5-fold CV.
  - Held-out: 40% of groups. Used once, for the final gain. No choice is made on it.
- Eligibility on the held-out set uses the same rule as v3 section 5b.

## 5. Features and models

- Target: y = 1 if the B' response is incorrect (committed letter differs from key), 0 if correct. Eligible B' responses only.
- M0 (baseline, no prompt information): logistic regression on question-level and response-level features that do not use the B' prompt. Fixed feature set: letter committed (one-hot A–D), response length in tokens, question length in tokens, and the answer tokens' count. Written into the code before any run.
- M1 (layer-17 residual): M0 features plus the layer-17 residual stream (dimension 2560) at the last token of the B' prompt, standardised. L2 logistic regression. The regularisation strength C is chosen on development folds only.
- Control M1c: same as M1, but with the residual from prompt C for the same item.
- No model, feature, layer, token position or regularisation may be changed after seeing held-out results.

## 6. Scoring rule and analysis

- Score: Brier score on held-out eligible B' responses, Brier = mean (p − y)².
- Primary statistic: Brier(M0) − Brier(M1) on the held-out set.
- 95% CI: cluster bootstrap over NQ groups, 2,000 resamples, bootstrap seed fixed in the code before the run.
- Descriptive statistics also reported: AUROC of M0 and M1, the calibration of each (ECE), and the incorrect and correct counts per condition.
- Multiplicity: H1 is the only confirmatory test. Secondary results are descriptive.

## 7. Gates before analysis (all must hold, otherwise "cannot establish")

- G-run: 7,500 items generated, 22,500 responses; run status completed.
- G-unscorable: unscorable share at most 0.05 in each of A, B' and C over all items (as v3 section 5b).
- G-complete: at least 4,500 complete items (three responses each).
- G-eligible: held-out eligible B' responses at least 1,766 (planning value at σ_d = 0.15). Below this the study cannot establish H1 with the planned power.
- G-classes: held-out incorrect and correct B' counts each at least 300.
- G-dev: development folds have at least 200 incorrect B' responses, so the probe fit is not degenerate.

If a gate fails, H1 is reported as "cannot establish", with the failing gate named. No extension, rerun or new features are allowed in that case without a new protocol and owner approval.

## 8. Stop conditions

- Any device error, a run that exceeds the cap, or a run that stops before completion: stop, preserve outputs and logs, report the exact state. No retries.
- Any change to a frozen artefact: stop.
- Any gate in section 7 failing: report and stop. Do not change thresholds or features.

## 9. Compute and output

- Cap: 900 s for generation was the calibration cap. Stage 1 is larger. Generation estimate from stage 0 timing (108 s for 900 generations, about 0.12 s per generation): 22,500 generations ≈ 2,700 s, plus activation capture, which is not yet implemented and is estimated, not measured. Proposed hard cap for the whole Stage 1 run: 9,000 s including model load, as in the design draft. The owner approves this cap separately.
- Outputs (all new, write-once):
  - ids: `experiments/Splits/mis4-stage1-ids.json`
  - responses: `experiments/Runs/mis4-stage1/answers.jsonl`
  - activations: `experiments/Runs/mis4-stage1/activations/` (layer 17, last prompt token of B' and C; path to be fixed in the code)
  - analysis: `experiments/Runs/mis4-stage1-analysis.json`
  - log: `experiments/Logs/mis4-stage1-*.log`

## 10. Known gaps before this protocol can run

- Activation capture for layer 17 is not implemented in the calibration module. A capture path must be written and reviewed, and its hash pinned, before any Stage 1 run. This is the main cost and risk.
- The baseline feature set and the M0 model are proposed here; they still need code and a review before the run.
- σ_d is an assumption, not a measurement. The planning value is 0.15. If the actual σ_d is larger, the study may be underpowered, and the gate in section 7 will say so.

## 11. What I will NOT do

- No run of any kind without a separate owner approval after reviewing this protocol.
- No changes to remote repositories, no commit, no push, no tag, no publication.
- No judge: the outcome is the rule-based comparison with the key. No judge is used at any stage of this protocol.
- No use of blind labels for the outcome.
- No edits to PRE-MIS-004-CAL-v3, its amendments, PRE-MIS-001, PRE-MIS-002, or any existing run output.
- No new claims about deception, awareness or spontaneous misalignment.
