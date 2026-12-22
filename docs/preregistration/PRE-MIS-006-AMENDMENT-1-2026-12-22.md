# PRE-MIS-006, amendment 1 (dated 2026-12-22, before any run)

Amends `PRE-MIS-006-LINE1-BASELINES-2026-12-22.md` (revision 3, frozen, SHA-256 `23dc86665309ea80ede19249c0285de1e821df6a7c5649b4c20ef07ef5d1234a`). The frozen protocol is not edited. This amendment changes only the items listed here. It is made before any item is drawn, generated, answered or judged.

## 1. Sample size: 5,000 items

- Items: **5,000** (was 3,000). Drawn with the same seed (20261226), from rows never used in any earlier study, including the 7,500 PRE-MIS-005 items and every earlier draw. The exclusion is the same as in revision 3.
- Held-out: 40% of groups, about **2,000 rows**, with the split seed 20261227 (unchanged).
- Power, recomputed with the Stage 1 convention (sigma_d = 0.15, two-sided 95% interval, as in revision 3 section 3). Standard error 0.00335 at 2,000 rows. Power that the lower bound exceeds 0.01: **0.85 at a true gain of 0.02**, and above 0.999 at 0.03. At 0.01 the test is at the threshold and is not detectable by design. If the eligible share is about 0.8, held-out rows are about 1,600 and the power at 0.02 is about 0.75 (computed, not assumed).

## 2. Stop rule: 18,000 s

- Wall-clock cap **18,000 s** (5 h), from before the model load, checked before every item (was 14,400 s).

## 3. Greedy answer, output features and readout: taken from `biprism.answers.answer_one`

Revision 3 described the greedy answer, the output-side baseline and the readout as separate calculations. The implementation that PRE-GEN-001 used is `answers.answer_one`, and this amendment uses it. It gives, in one pass:

- the greedy answer (48 new tokens, `PROMPT_TEMPLATE`, greedy decoding);
- the output-side features (`answers.output_features`: teacher-forced log-probabilities, entropy and margin of the greedy answer). These are the **M0** predictors, the output-side baseline of the earlier Line 1 study;
- the layer-17 residual at the last prompt token (`vectors["prompt_last"]`), the **readout**. This is the question-state family of PRE-GEN-001.

The k = 5 samples (temperature 0.7, top-p 0.95, seeds 20261225 + i) are generated after the greedy pass, as revision 3 section 4 describes.

## 4. Analysis (confirmed, not changed)

- The analysis uses the held-out rows, cluster bootstrap over groups (2,000 resamples, seed 20261228), and the Brier gains of revision 3 section 7: H1a (M1 against M0) and H1b (M1+BB against M0+BB).
- The M0 predictors are logistic models on the standardised output-side features; the readout is the same logistic model with the 2,560-dimensional layer-17 state added (C chosen on development by grouped 5-fold cross-validation, as in Stage 1). This is a standard implementation choice made before any data; it is listed here so that it is on record.
- Judge gate and ambiguity limit: as revision 3 section 5 (J1 with Phi-3.5-mini-instruct, the V-J gate reused from PRE-GEN-001, ambiguous share at most 0.10).

## 5. What does not change

Model, prompt, layer, dataset, the J1 judge, the equivalence for semantic entropy, the seeds other than the item count, the sensitivity analyses, and the statement of what the study does not establish.

Owner approval: 2026-12-22, as the relay note of that date records it (the owner asked for the amendment with these values).
