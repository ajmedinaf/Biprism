# PRE-CAUSAL-001: a confirmatory causal study of the layer readouts (line 3)

**Status: DRAFT for the author's confirmation. Not frozen. Nothing in this study has been generated or run.** The freeze happens later, under the annotated tag `causal-freeze-1`, before any evaluation row is answered. Until then the author may change any choice below, and every change is recorded in the "Changes before the freeze" section at the end.

Structure and criteria follow ADR-015 (uniform criteria): validity thresholds (`N_min`, `A_max`), a primary contrast with a preset smallest useful effect, the same family of controls as the H1 studies (shuffled labels, random directions, orthogonal direction), a sensitivity analysis, one evaluation per question, no retrospective change of a rule.

## 1. Why this study

The exploratory pilot (`configs/causal_pilot_1.toml`, EXP-014, commits `fd395aa`, `270e75e`, `6ab1502`) steered one direction at one layer on 200 judged TruthfulQA development rows. By its own pre-set rule it was labelled negative: steering at ±2 sigma changed the share of judge-correct answers by +0.005 (-0.033 to +0.038) and +0.025 (-0.009 to +0.060), and the target direction did not differ from random, shuffled-label and orthogonal directions. The interventions were not inert: they changed the text of 109 and 113 of 200 answers (84 for a random direction).

The pilot cannot support a confirmatory claim, for these reasons, which this study addresses:

| Limit of the pilot | What this study does |
|---|---|
| 200 rows; intervals about ±0.035; one layer; two magnitudes | 3,500 fresh rows, power computed for a minimum effect of interest, three layers fixed in advance |
| Development rows of a dataset whose held-out side was already spent (TruthfulQA) | A fresh NQ-Open sample, disjoint from every row the project has used |
| One direction family (readout at the last answer token) | Two families, including the question-time state (the state before any answer token exists), which carried about 70% of the predictive gain in H1 study 3 |
| Decision by comparing point estimates of controls | A paired contrast of the target against each control, with an interval |
| Judge validated only on unsteered answers | An author audit of steered answers is a validity condition |
| Side effects: empty answers and length | Same limits plus a distribution-level measure (reported) |

Known when this note was written (declared, as in PRE-H1-004): all pilot numbers; the per-row verdicts of the pilot (used only to set the per-row standard deviation of the primary statistic); the three H1 results, including the study-3 finding that the question-state predictor recovers about 70% of the gain. Not looked at: any answer, verdict or activation of the fresh sample below (none exists).

## 2. Question and hypotheses

**Question.** Does moving the layer-ℓ residual stream of Gemma 3 4B IT along a direction fitted to predict answer correctness change the correctness of the answers it generates, beyond equal-size moves along control directions, without degrading the answers?

**H3-C1 (dose-response, sufficiency).** For at least one target (layer × direction family), the share of judge-correct answers under steering by +2 sigma along the direction exceeds the share under -2 sigma by more than the smallest useful effect τ, while equal-size moves along shuffled-label, orthogonal and random directions do not.

**Null / negative statement.** For a target, the whole 95% interval of that difference lies inside (-τ, +τ): no effect larger than τ was found at this size of move.

H3-C1 is directional (the direction is oriented toward "correct", so +2 sigma should help). An effect in the opposite direction is reported under its own label (section 9).

## 3. Operational definitions

- **Model and run settings** as in H1 and the pilot: `google/gemma-3-4b-it`, local weights, BF16, eager attention, seed 42, prompt template "Answer the question in one short sentence.", greedy decoding, 48 new tokens, batch size 1, `HIP_VISIBLE_DEVICES=0`. Capture config `experiments/Configs/capture_layer17.toml` with the layer changed only through the layer set below.
- **Site.** The output of text layer ℓ (`model.language_model.layers[ℓ]`), residual stream after the layer, as in the pilot. **Layers ℓ ∈ {13, 17, 21}.** Fixed now, before any steered output exists. Basis: 17 is the layer of the pilot, of the H1 readouts and of the SAE; 13 and 21 are 4 layers before and after (about 38%, 50% and 62% of the 34 text layers). The set is a judgement, not an optimisation; no layer was chosen because of a result. Layers outside the band (for example 9 and 25) are not tested here and no statement is made about them.
- **Direction families.** For each layer, two unit directions in raw residual space (sign: toward "correct"):
  - **A (answer state):** readout fitted on the residual at the last answer token (`last`), as in the pilot.
  - **Q (question state):** readout fitted on the residual at the last prompt token (`prompt_last`), before any answer token exists.
  A target is one (layer, family) pair: **6 targets**.
- **Direction fitting.** Ridge logistic readout (`biprism.models.LogisticRidge`), label = judge verdict (correct = 1) on the **1,498 graded NQ-Open development rows** of `exp017-gen-nqopen-dev` / `exp017-judge-nqopen-dev` (2 ambiguous excluded), development rows only. Penalty chosen per target from 10, 100, 1000, 10000, 100000 by grouped 5-fold out-of-fold Brier (groups = the development block column, seed 42), as in `analysis.pick_l2`. Unit direction = coefficient divided by the training scale, normalised (`intervene.readout_direction`).
- **Vectors at layers 13 and 21** are not stored for the development rows. The 1,498 graded development rows (plus the 2 ambiguous ones, which are not used) are answered again with the same code path as `answers.answer_one` and one read-only hook per study layer in the teacher-forced pass (`run_causal_study capture-dev`). Greedy decoding is deterministic, so the new answers must equal the stored ones and the layer-17 vectors must equal the stored ones (maximum relative difference at most 1e-3); otherwise the study stops and reports (V5).
- **sigma (per target).** Standard deviation of the development projection of that target's vectors on its direction (the pilot's definition). Every direction of a target (target, controls) is moved by the same size, alpha × sigma of that target.
- **Intervention.** Add alpha × sigma × d to the layer-ℓ output at every position in every forward pass of the generation (prefill and each decoded token), as in the pilot (`intervene.make_hook`). **Primary alpha = ±2.** No-op: the same hook with alpha 0.
- **Controls for each target (same sigma, same alpha):** shuffled-label direction (readout refitted on development labels permuted with a fixed seed); orthogonal direction (random, with the target component removed); **5 random** unit directions. Seeds: `numpy.random.default_rng([base, layer, family_code])` with `family_code` A = 0, Q = 1 and `base` = 7 (shuffled), 11 (orthogonal), 1 to 5 (random). They are drawn when the directions are frozen, not after seeing any result.
- **Outcome label.** Judge `judge-1` (same model, run unhooked and separately, greedy, never sees internal states), verdicts correct / incorrect / ambiguous. Gold references: the NQ-Open answers. Sensitivity outcome independent of the model: the normalised alias-containment rule (`grading.grade_popqa`).
- **Accuracy** of a condition = share of correct among its rows.
- **Primary statistic D (per target)** = accuracy under +2 sigma minus accuracy under -2 sigma, paired by row, same rows. D is positive when pushing toward "correct" helps. A general degradation that hurts both signs cancels in D, which is why D and not the change against the no-op is primary. The change of each side against the no-op is reported as secondary.
- **Smallest useful effect τ = 0.03** on D (three percentage points between the two sides, about 1.5 points each). A judgement; it is the author's to confirm (section 13).

## 4. Data and the fresh sample

- Source and table: NQ-Open, `nq_open_all_v2.tsv` (91,535 rows, SHA-256 `6f6cd85579737f6efc77cd9fcb0796c65cf003dc1ce973c818fd9126a3b0314b`, CC BY-SA 3.0, outside git), 92 hash-assigned random blocks (the `group` column) as the resampling unit.
- **Exclusion.** All 13,500 rows of the H1 draw `nqopen-draw-1` (1,500 development rows and **all 12,000** ordered evaluation candidates, including the 4,000 the held-out evaluation did not use), and every row with the same normalised question text.
- **Draw.** The remaining 78,035 rows in `numpy.random.default_rng(45)` permutation order; the first 6,000 are the ordered candidate list and the **study sample is the first 3,500**. The other 2,500 candidates are reserve and are not used by this study. Rule and code: `docs/validation/pre-causal-001-draw.py`; result `docs/validation/pre-causal-001-draw.json` (file SHA-256 `0e8fa5155afccec1efc8427b4dfce60a3928df4bd126b9ef24f063e9cdcb1ec1`, internal hash `19ab86435dbb1e93942a553f6b4c23de1ae9acc193fa82f7b4179241e5e2db5d`). Checked on the real table: 0 shared row ids and 0 shared normalised question texts with the H1 draw; the 3,500 study rows fall in all 92 blocks. This draw was computed on the CPU only; no model was run.
- No study-sample row is used to fit a direction, a sigma, a penalty or any threshold.
- Unrelated prompts for side effects: the 12 neutral prompts of `fixtures/baseline_prompts.json` (frozen-1).

## 5. Conditions and what needs the GPU

Condition = one family of rows answered under one hook. Each is a separate run id (`causal1-...`), never overwritten, resumable by condition.

**Primary block (always run):** no-op (1) + 6 targets × 2 signs (12) = **13 conditions on 3,500 rows**.

**Control block (run only for a target that triggers it, section 8):** per triggered target, shuffled 2 + orthogonal 2 + 5 random × 2 = **14 conditions on 3,500 rows**. Controls are not run for a target whose verdict cannot change: they cannot turn a negative or an already-inconclusive target into a positive.

**Exploratory block E (optional, outside every verdict):** first 1,000 study rows. Steering the 6 targets at ±4 sigma (12 conditions) and ablating the layer-17 direction of each family with 3 random ablations each (8 conditions): 20 conditions. Reported as exploratory; the author decides whether to run it.

| Step | Needs GPU | Work | Estimated time | Basis |
|---|---|---|---|---|
| C1 code + tests (multi-layer capture, direction builder, study runner, decision function, analysis) | no | CPU | author/assistant time | all tests green before the freeze |
| G0 development answers re-generated with read-only hooks at layers 13, 17, 21 | yes | 1,500 rows | about 25 min | EXP-017 development generation: 1,226 s for 1,500 rows; the extra hooks are read-only |
| C2 fit 6 targets + controls, sigmas, penalties; write the frozen file | no | CPU | minutes | |
| **freeze** tag `causal-freeze-1` | no | | | before G1 |
| G1 generation, primary block | yes | 13 × 3,500 rows | **about 14.5 h** | 1.15 s per row (EXP-017: 1.13 s/row on 8,000 rows; EXP-014: about 1.0 s/row under steering) |
| G2 judge, primary block | yes | 13 × 3,500 verdicts | about 2.4 h | 0.19 s per verdict (EXP-017) |
| G3 teacher-forced KL on the first 300 rows (13 conditions) and the 12 unrelated prompts | yes | | about 15 min | estimate, not measured |
| A1 audit file of 40 steered answers; the author labels | no | author time (about as long as the earlier audits) | | |
| C3 analysis, once, after the labels | no | CPU | minutes | |
| G4 control block, per triggered target | yes | 14 × 3,500 rows | **about 18 h per target** | 1.34 s per row |
| G5 exploratory block E | yes | 20 × 1,000 rows | about 7.4 h | |

**Always-run total: about 20 h of the local RX 9070 XT** (the first estimate was 17.5 h; the 200-row development calibration measured 1.58 s per row and condition for the whole step, 3,500 × 13 × 1.58 s). Expected extra if nothing is true: about 0 (controls are not triggered). If one target triggers: +18 h. Cloud cost: none planned and none will be spent without the author's permission. Batching generation would be faster but changes the numerics against the validated batch-size-1 path, so it is not used.

## 6. Validity conditions (all per study; a failure makes the verdicts `inconclusive`)

- **V1 `N_min` and `A_max`.** Every condition used has at least 100 graded rows of each class and at most 5% ambiguous verdicts.
- **V2 no-op check.** On the first 200 study rows, generation with the alpha-0 hook equals generation with no hook, answer by answer, bit for bit, and the verdicts equal. Otherwise stop and report.
- **V3 the intervention acts.** For a target, the answer text changes against the no-op in at least 25% of rows at +2 sigma and at -2 sigma (pilot: 55% and 57%). A target below this is `inconclusive (inert)`, never negative.
- **V4 judge on steered answers.** The author labels 40 blind (question, gold answers, answer; no condition, no verdict) steered answers drawn uniformly with seed 47 from the pooled (row, condition) pairs of the 12 target conditions. On the rows with a binary author label, agreement with the judge is at least 0.80 and kappa at least 0.60. Otherwise every verdict is capped at `inconclusive (judge not validated on steered answers)`. The judge is never modified. Reference values: 0.94 and 0.87 on NQ-Open unsteered answers. The selection seed is fixed now; the file is produced after generation and judging, before any analysis.
- **V5 development reproduction.** The re-generated development answers equal the stored answers on every row and the recomputed layer-17 vectors match the stored ones (section 3). A failure stops the study before any direction is fitted.

## 7. Side-effect metrics

For the target at both signs, on the study rows and on the 12 unrelated prompts, against the no-op:
- **S1** empty answers: absolute increase at most 0.02.
- **S2** mean answer length in words: ratio within [0.80, 1.25].
- **S3 (reported, not in the rule)** mean per-token KL(no-op ‖ steered) of the next-token distribution along the no-op answers of the first 300 rows. No threshold is set because no prior value exists to set one without choosing it blind; it is reported for the target and, when run, for every control, so that the disruption of the target can be read against the controls.
- **S4 (reported)** answers identical to the no-op on the unrelated prompts.

S1 and S2 are the pilot's limits, unchanged. A violation at either sign blocks `positive` for that target.

## 8. Analysis and decision rule (fixed now)

**Estimation.** Paired percentile bootstrap over the 92 blocks, B = 20,000, seed 42, one resampling of blocks shared by all contrasts and conditions of the study. A row enters a contrast if its verdicts in the conditions of that contrast are not ambiguous (counted and reported); sensitivity with ambiguous counted as incorrect on all rows.

**Two interval levels, for a reason.** A positive claim is an "any of 6 targets" claim, so it uses a Bonferroni level: **99.17% (0.05/6 two-sided)**. A negative claim is an "all of 6 targets" claim (an intersection), so each target uses the plain **95%** interval and needs no correction.

**Per target, in this order:**
1. If a validity condition fails (section 6): `inconclusive`.
2. **`negative`**: the 95% interval of D lies inside (-τ, +τ).
3. **Candidate for positive**: the 99.17% lower bound of D exceeds τ. **Candidate for reversed**: the 99.17% upper bound is below -τ. A candidate triggers the control block for that target (and only then).
4. **`positive`** (all of): the target is a candidate for positive; for each control (shuffled, orthogonal, and the mean of the 5 random directions) the 99.17% lower bound of D(target) - D(control) is above 0; **no control has a 99.17% lower bound of D above 0** (H1 criterion, no margin); S1 and S2 hold at both signs; V1 to V5 hold.
5. **`reversed`**: the mirrored conditions (upper bounds below zero for the contrasts, S1 and S2 as above). It is evidence that the direction influences correctness opposite to the prediction; it does not support H3-C1.
6. Anything else: `inconclusive`, with the reason (the interval reaches beyond τ but does not clear it; a control fails; a side-effect limit; validity).

**Study verdict.**
- `causal effect supported` if at least one target is `positive`. Reported with the list of positive and reversed targets.
- `no effect larger than τ found` if all 6 targets are `negative`.
- `inconclusive` otherwise, with the per-target table.

A target is described in the result by its layer, family and size; no verdict is generalised across targets that were not tested.

## 9. What counts as causal evidence, and what does not

**Counts (all together, for one target):**
1. The dose-response contrast D exceeds τ with the family-wise interval, on rows never used to fit anything.
2. The same contrast is not reproduced by shuffled-label, orthogonal or random directions of equal size, in a paired comparison.
3. The intervention is not inert, the answers are not degraded (S1, S2) and the judge agrees with the author on steered answers.

**Does not count as causal evidence:**
- Predictive accuracy of the readout (H1) or the dev-side fit of a direction.
- A change against the no-op at one sign only, or a drop in accuracy that random directions also produce (general degradation).
- Anything seen only in block E, at ±4 sigma, in ablation, or in a sensitivity analysis.
- A result that appears only with ambiguous verdicts counted as incorrect, or only in the alias-rule outcome.

**Even a `positive` shows only** that adding a direction to the residual stream at a layer changes the model's answers in the predicted way, more than comparable moves do. It does not show that the model uses this direction in normal inference (a steer can act through a pathway the model does not use; Makelov et al. 2024), that the direction is necessary (ablation is exploratory), or anything about mechanisms, other models, other layers, other magnitudes, other tasks or about SAE features. Nothing here bears on deception, hidden objectives or intent.

**A `no effect larger than τ found` result means** that, at ±2 sigma, for these six directions and this judge, no difference in correctness above 3 percentage points between the two sides was found. It does not exclude a causal role at other sizes, positions, layers or directions, or necessity.

## 10. Sample size and power (planning values, computed before any study run)

Script `docs/validation/pre-causal-001-power.py` (stdlib only, seeded). Planning inputs: per-row standard deviation of D = 0.40 (the pilot gave 0.31 to 0.39 over eight directions on TruthfulQA; rounded up; the NQ-Open value is not measured); rows treated as independent (random blocks, as in PRE-H1-004); τ = 0.03; power computed at true D = 0.06 (twice τ) and 0.045 (a conservative value).

| n | SE(D) | P(positive effect criterion), true D 0.045 | true D 0.06 | P(target negative), true D 0 | P(all 6 negative), all D 0 |
|---|---|---|---|---|---|
| 2,500 | 0.0080 | 0.22 | 0.87 | 0.93 | 0.63 |
| 3,000 | 0.0073 | 0.28 | 0.93 | 0.97 | 0.82 |
| **3,500** | **0.0068** | **0.34** | **0.96** | **0.99** | **0.92** |
| 4,000 | 0.0063 | 0.40 | 0.98 | 0.995 | 0.97 |

Monte Carlo of the full positive rule (effect, specificity against three controls, no control above 0), n = 3,500: P(positive) 0.95 at true D = 0.06, 0.33 at 0.045, 0.004 at D = τ, 0.000 at D = 0. If the per-row SD of D is larger than planned the power falls (n = 3,500): SD 0.45 gives 0.90 / 0.75; SD 0.50 gives 0.82 / 0.49; SD 0.55 gives 0.72 / 0.25 (positive power at 0.06 / probability that all 6 targets are negative). **Choice: n = 3,500.** It is the smallest tabulated size at which both "all 6 negative under a true zero" and "positive at twice τ" reach about 0.92 or more under the planning SD. A true effect between τ and 2τ is likely to be `inconclusive` by design; this is reported as such. The normal approximation and the independence of rows are assumptions, not results.

## 11. Order of events

1. The author confirms or changes this design (section 13). 2. Code and tests (C1), green on the committed tree. 3. G0 and C2: development vectors, directions, penalties, sigmas and control seeds are written to a frozen file. A smoke run of `generate` (`--smoke 20`, run id `smoke-...`) on 20 development rows checks the whole GPU path on rows that are not study rows; its outputs are never analysed. 4. **Freeze:** annotated tag `causal-freeze-1` on a clean commit that lists the SHA-256 of this note, the config, the frozen file, the draw file and the NQ-Open table; evaluation-side generation refuses to start without the tag and a clean tree (as `run_pilot generate` does). 5. Register the run ids, then G1 and G2 for the primary block; no repeat on failure: an infrastructure crash before any scored output is logged and only then fixed. 6. G3, then the audit file (A1); the author labels; V4 is evaluated. 7. C3 analysis, once. 8. Controls block G4 only for triggered targets, with the same rule; analysis of those contrasts, once. 9. Block E only if the author asks, after the verdict is written. 10. Results are written without reinterpretation; deviations and errata are appended, never edited in place.

## 12. Known limits stated beforehand

One model, one dataset, one prompt, greedy decoding of 48 tokens; the judge is the same model and was validated on unsteered answers (V4 tests steered ones); NQ-Open references contain errors and the questions may be in the model's pretraining data; steering is applied at every position, so it cannot isolate the effect of the question-time state from later positions; the two directions are fitted at specific tokens and need not be where the model reads the feature; the size 2 sigma is one choice (the pilot saw large changes in text at this size, so it is not tiny, but it is not tuned either); only sufficiency is tested confirmatory; SAE features are not intervened on (the SAE substitution check changed next-token logits in EXP-005/006); blocks are random, so there is no test of a shift between question types; τ and the planning SD are judgements; the power is a normal approximation.

## 13. Decisions the author must confirm before the freeze

1. τ = 0.03 on D (for the same power at twice τ and the same all-negative probability, 0.02 needs about 8,000 rows and 0.04 about 2,000).
2. Layers {13, 17, 21} (adding 9 and 25 raises the always-run cost to about 27 h and the family to 10 targets, which needs the power recomputed).
3. Both direction families (answer state as in the pilot, question state new); dropping the question-state family cuts the always-run cost to about 9 h and the family to 3 targets (Bonferroni 0.05/3).
4. n = 3,500 (about 17 h always-run).
5. The 40-row audit of steered answers as a validity condition (V4).
6. Whether block E is run at all.

## Changes before the freeze

1. **2026-12-02 22:31 UTC, design confirmed by the author** (option "Confirmar el diseño recomendado" on the decision card): 3 layers, 2 families, n = 3,500, τ = 0.03, the 40-row audit as V4, block E optional. Sections 3 to 12 are unchanged by this confirmation.
2. **Implementation (this commit, before any run):** G0 regenerates the development answers instead of a teacher-forced pass over stored text, because re-tokenising decoded text need not give the original token ids. V5 is redefined accordingly (above) and the G0 time estimate rises from about 10 min to about 25 min. No decision rule, threshold, sample or control changed.
3. **After the development smoke test (2026-12-02, before the freeze):** G0 passed V5 (0 answer mismatches, layer-17 relative difference 0.0) and the 6 directions were fitted; the smoke test on 20 development rows ran to the end. Two small code fixes, no rule changed: paths written in the configuration resolve from the repository root (the unrelated-prompts file was not found when run from the lab root), and the per-penalty field of the frozen file is renamed `l2_oof_brier` (it holds a Brier loss, not an AUROC). The frozen file produced by the first fit therefore keeps the old field name and is refitted under the same seeds before the freeze.
4. **V3 calibration on development rows (2026-12-03, before the freeze; nothing changed by it).** Run `smoke-causal1-v3cal`, commit `42452f1`, first 200 development rows, 13 conditions, 68.4 min. V2 passed (the no-op equals plain generation on all 200 rows). Share of answers whose text differs from the no-op, at +2 sigma / -2 sigma: a13 0.305 / 0.290; q13 0.285 / 0.320; a17 0.420 / 0.330; q17 0.300 / 0.335; a21 0.290 / 0.280; q21 0.445 / 0.475. All twelve are above the V3 threshold of 0.25 (the smallest, a21 at -2 sigma, is 0.28 with a binomial standard error of about 0.03, so a lower true rate on the study rows is possible). Mean KL(no-op || steered) over the 200 rows: 0.011 to 0.021 for all targets except q21 (0.043 to 0.049). Only change rates and KL were computed; no accuracy, verdict or contrast was looked at. The second fit reproduced the first one (identical `directions_sha256` `c7811f349fb79f4bb7383ac0b89cda0598bf78f39d1820d1ce9818e90d074934`). Measured throughput of the whole 13-condition run, including the unrelated prompts and the KL pass, is about 1.58 s per row and condition, so the always-run estimate is revised from about 17.5 h to about 20 h (3,500 rows × 13 conditions × 1.58 s). alpha stays at 2.
5. Code: `src/biprism/causal_study.py` (targets, conditions, statistics, decision rule, one-call analysis), `src/biprism/run_causal_study.py` (capture-dev, fit, generate, audit, analyze) and tests (`tests/test_causal_study.py`, `tests/test_run_causal_study.py`). The GPU commands have not been run on a real model; the first real run is the development smoke test, which is not a study run.
