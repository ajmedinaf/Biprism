# PRE-GEN-001: how far do the predictive and causal findings generalise?

**Status: DRAFT for the author's approval. Not frozen. Nothing in this study has been generated, downloaded or run.** The freeze happens later, under the annotated tag `gen-freeze-1`, before any answer of a new model or any new condition is generated. Until then the author may change any choice below; every change is recorded in "Changes before the freeze" at the end. Studies already closed (PRE-H1-002, PRE-H1-003, PRE-H1-004, PRE-CAUSAL-001) and their tags `h1-freeze-1..3` and `causal-freeze-1` are not touched, and none of their rules or results is revised here.

Structure and criteria follow ADR-015 (uniform criteria): validity thresholds, a primary statistic with a preset smallest useful effect, the same control families, one evaluation per row, no retrospective change of a rule. Where this study reuses a rule of an earlier study it says so; where a number differs it says why.

## 1. Why this study

Four studies are closed, all on one model (Gemma 3 4B IT), one judge family (the same model grading its own answers), short-answer factual questions and, for the predictive studies, one layer (17):

- H1 (predictive): the layer-17 readout adds about 0.03 of Brier to an output-side predictor (supported on NQ-Open, combined over three datasets; studies 1 and 2 inconclusive alone). About 70% of the gain is available from the question state, before any answer exists.
- CAUSAL-1: steering the answer-state and question-state readout directions at layers 13, 17 and 21 by ±2 sigma changed 29% to 51% of answers but moved accuracy by no more than about 2 points in either direction: six targets negative.

Each of these supports only "in this set-up". The joint synthesis (`/mnt/project-files/results/sintesis-conjunta-h1-causal.md`) lists what would be needed to say more: other models, other layers and push sizes, a test of necessity (ablation), and a judge that is not the model being judged. This study asks those questions with rules fixed before any new answer exists. It cannot make a claim about "language models in general": the widest claim it can support is the one in section 9, limited to the models, layers, datasets and judges actually tested.

## 2. Questions and hypotheses

Each hypothesis has one decision rule (section 8) and one pre-written wording of the conclusion (section 9).

- **G-P (predictive generality).** The H1 effect (readout adds at least 0.01 of Brier to the output-side predictor, controls clean) holds at the primary layer of each model tested, with a judge that is not the model being judged.
- **G-D (depth).** The predictive effect is not an artefact of layer 17: its profile over six relative depths is reported for every model; no decision is taken per non-primary layer.
- **G-S (share before the answer).** The share of the gain that the question state recovers is "mostly before the answer" (lower bound at least 0.5) in each model.
- **G-C (causal generality at ±2 sigma).** In each new model, for at least one of six targets (3 layers × 2 direction families), steering by +2 sigma raises accuracy over −2 sigma by more than tau, with controls clean (H3-C1 of PRE-CAUSAL-001, unchanged).
- **G-L (layers outside the band, Gemma 3 4B).** Same as G-C for three layers outside the 13 to 21 band (depths 0.25, 0.75 and 0.88).
- **G-M (push size, Gemma 3 4B).** Same as G-C at ±4 sigma on the six original targets.
- **G-N (necessity, Gemma 3 4B).** Removing the component along the direction (mean ablation) at a layer lowers accuracy by more than tau, more than ablating random directions does.
- **G-J (judge independence).** Every decision of G-P, G-C, G-L, G-M and G-N is the same under the cross-model judge J1 and the same-model judge J0.

## 3. Models, layers and directions

- **G4** `google/gemma-3-4b-it` (reference; local weights, BF16, 34 text layers). **G1** `google/gemma-3-1b-it` (same family, smaller). **X** a second-family instruction model of at most about 4B parameters that fits the 16 GB GPU in BF16 without quantising: proposed `microsoft/Phi-3.5-mini-instruct` (MIT, 3.8B). The author chooses G1 and X (decision card of 2026-12-03). Each model is downloaded by the author, from its official repository; the license, the revision and the SHA-256 of the weight files are recorded before the freeze. Fallback if X fails the hook, memory or reproduction checks of section 7 (a technical failure, never a result): `Qwen/Qwen2.5-3B-Instruct`, subject to the same checks and a license check. No model above about 4B is used locally (BF16 does not fit; quantising changes numerics, which the project excludes); a larger model would need cloud GPU and the author's permission.
- **Layers.** For a model with n text layers and relative depth d in {0.25, 0.38, 0.50, 0.62, 0.75, 0.88}, layer = nearest integer to d·n, ties upward. G4 (n = 34): {9, 13, 17, 21, 26, 30}. G1 (n = 26): {7, 10, 13, 16, 20, 23}. X (n = 32): {8, 12, 16, 20, 24, 28}. The rule is fixed now; each n is checked against the model config before the freeze and the numbers are corrected only if a config disagrees. **Primary layer = depth 0.50** (G4: 17, G1: 13, X: 16). The set is a judgement, not an optimisation; no layer was picked because of a result.
- **Residual stream site and directions.** As in PRE-CAUSAL-001: output of text layer ℓ; two families, A (readout at the last answer token) and Q (readout at the last prompt token); ridge-logistic, penalty by grouped 5-fold out-of-fold Brier; unit direction in raw space; sigma = SD of the dev projection. Fitted on development rows of the same model only. Causal layers for the new models use depths 0.38, 0.50 and 0.62 (G1: {10, 13, 16}, X: {12, 16, 20}); the Gemma 3 4B extension uses depths 0.25, 0.75 and 0.88 ({9, 26, 30}).
- **Steering and ablation.** Steering adds alpha·sigma·d at the layer output at every position of every forward pass, alpha ∈ {+2, −2} (G-C, G-L) or {+4, −4} (G-M). **Mean ablation**: x' = x − ((x·d) − mu_d)·d, where mu_d is the mean dev projection on d, at every position. No-op = identity hook.
- **Controls** as in PRE-CAUSAL-001 (shuffled-label, orthogonal, five random directions), run only for a target that is a candidate under its rule. For ablation the control is random directions (three) ablated the same way.

## 4. Data, samples and the dev / evaluation separation

Rule: a row that fits anything (direction, penalty, sigma, mu, threshold) is never evaluated; a row that was evaluated for a model never fits anything for that model; no rule is changed after any evaluation row is answered.

| Use | Rows | Fit | Evaluate |
|---|---|---|---|
| NQ-Open development, all models and all layers | the 1,498 graded rows of `nqopen-draw-1` development (H1-3) | readouts, directions, sigma, mu, penalties | never |
| NQ-Open predictive evaluation (G-P, G-D, G-S) | **fresh draw, seed 46**: from the NQ-Open table remove the 13,500 H1 draw rows and the 6,000 CAUSAL-1 candidates (and equal normalised texts); permute; first 8,000 | never | once per model |
| NQ-Open causal evaluation (G-C, G-L, G-M, G-N) | the CAUSAL-1 study sample (seed 45, first 3,500, 92 blocks) | never | once per condition |
| PopQA and TruthfulQA, new models only | the frozen development and evaluation sides of PRE-H1-003 and PRE-H1-002 (new models have never seen them) | dev side | eval side |
| PopQA and TruthfulQA, Gemma 3 4B, layers other than 17 | the evaluation side of H1, already spent for layer 17 | dev side | **reported as exploratory, outside every decision** (the held-out side is no longer fresh) |

The CAUSAL-1 no-op answers of G4 on the 3,500 rows are reused as the no-op of G-L, G-M and G-N (identical code path, checked by V2 on 200 rows). New models are evaluated on the same 3,500 rows: the rows are fresh for them. Rows are treated as independent within the 92 random blocks, as before. The draw rule and file are written and hashed before the freeze (CPU only), as `docs/validation/pre-gen-001-draw.*`.

## 5. Judges

- **J0** same-model judge (the project's judge-1 prompt, model unhooked): the label used in all closed studies.
- **J1** cross-model judge, the **primary label of this study**: the judge-1 prompt, unchanged, run by a model of another family than the one answering. G4 and G1 answers are judged by X; X answers are judged by G4. The judge is never tuned.
- **J2** the alias rule of the earlier audits, reported as a sanity check only (kappa 0.66 against the author on PopQA, weak on some groups).
- **Judge gate (V-J).** Before any evaluation row is judged, for each (answering model, judge) pair the author labels 40 blind development answers (seed 43 logic, as before). J1 enters the primary analysis only if agreement with the author on the binary rows is at least 0.80 and kappa at least 0.60. If a pair fails, that pair's decisions are reported under J0 only, the failure is recorded, and **G-J is then "not established" for that model**; J1 is not replaced after seeing results. For steered answers a second 40-row blind audit per model is part of V4 as in PRE-CAUSAL-001.
- Ambiguous verdicts are excluded from a contrast and counted; sensitivity with ambiguous = incorrect.

## 6. Conditions, order and GPU time

Time uses measured throughput of the 4B (1.58 s per row and condition for generation plus J0 judging; 0.19 s per row for an extra judge pass). The new models' speed is not measured; the 4B figure is used as an upper bound for all.

| Tier | Content | Rows × conditions | Upper bound |
|---|---|---|---|
| T1 | G-P, G-D, G-S: NQ-Open fresh 8,000 for G4, plus dev (1,498) and 8,000 for G1 and X; PopQA and TruthfulQA for G1 and X (sizes of the frozen sides, at most about 9,500 and 820 rows each); capture of all six layers in one teacher-forced pass per answer | about 48,000 answered rows | about 21 h, plus J1 pass about 2.5 h |
| T2 | G-C in G1 and X: 13 conditions each (no-op + 3 layers × 2 families × 2 signs) on 3,500 rows | 2 × 13 × 3,500 | about 40 h (less if the 1B is faster) |
| T3a | G-L: G4 at layers {9, 26, 30}: 12 conditions | 12 × 3,500 | about 18.5 h |
| T3b | G-M: G4 at ±4 sigma on the six original targets: 12 conditions | 12 × 3,500 | about 18.5 h |
| T3c | G-N: G4 mean ablation of the six original targets: 6 conditions | 6 × 3,500 | about 9.5 h |
| T4 | J1 pass over all 69 causal conditions (the 13 of G4 CAUSAL-1 included, 13 + 13 for G1 and X, 30 for T3): 69 × 3,500 verdicts at 0.19 s | judging only | about 13 h |
| Controls | per triggered target of any claim (14 conditions for steering; 3 random ablations for ablation): not run unless a target is a candidate | 14 × 3,500 | about +18 h per steering target; +5 h per ablation target |

**Always-run total: about 123 h on the local RX 9070 XT**, in tiers T1, T2, T3, T4 in that order (about 5 days of continuous running, spread over the weeks the author chooses). Cloud cost: none planned; none will be spent without the author's permission. Batch size 1 as validated. The run is resumable by condition; a stop or a failed condition is recorded and resumed, never reinterpreted. **Stop rule**: if time runs out, the tiers completed in this order are reported and the rest are declared "not run"; a tier is never skipped because of how an earlier tier came out.

## 7. Validity conditions (a failure makes the affected verdicts `inconclusive`)

- **V1** at least 100 graded rows of each class per condition; at most **10%** ambiguous (author's decision of 2026-12-03, see "Changes before the freeze"). Between 5% and 10% a decision stands only if the same decision holds with ambiguous verdicts counted as incorrect; otherwise it is `inconclusive`.
- **V2** no-op equals plain generation, bit for bit, on the first 200 study rows, for every model.
- **V3** the intervention acts: text changes against the no-op in at least 25% of rows at each sign of a target (a target below this is `inert`, never negative). For ablation: at least 10% of rows change; below this the target is `inert`.
- **V4** blind author audit of 40 steered answers per model (judge agreement at least 0.80, kappa at least 0.60), as in PRE-CAUSAL-001.
- **V5** development reproduction for each new model: the re-generated dev answers equal the stored ones (same code path, same weights); the hook at every study layer reads a finite residual of the expected width.
- **V6** the draw, the configs and every frozen vector file carry their SHA-256 in the freeze tag.
- **S1, S2** side effects as in PRE-CAUSAL-001 (empty answers up by at most 0.02; mean length ratio within 0.80 to 1.25), at both signs, on the study rows and the 12 unrelated prompts. **S3** KL on the first 300 rows is reported.

## 8. Statistics and decision rules (fixed now)

Estimation as in PRE-CAUSAL-001: paired percentile bootstrap over the 92 blocks, B = 20,000, seed 42, shared resamples. Each **claim family** has its own family-wise two-sided level of 0.05; there is no correction across families, and the number of families is stated in section 9.

- **G-P (per model, NQ-Open, primary layer, label J1).** H1 rule unchanged: Brier of the output-side predictor minus Brier with the readout added; supported if the 95% lower bound exceeds 0.01 and no control (shuffled labels, random features, metadata only) has a lower bound above 0; not supported or inconclusive per `final_eval.decide`. Datasets other than NQ-Open are reported under the same rule as secondary units.
- **Pooling.** Per model, a fixed-effect and DerSimonian-Laird estimate over its datasets, with I² (limit 50%). Across the three models no pooled estimate is a decision (three units cannot estimate heterogeneity); they are listed side by side.
- **G-D.** The same contrast at the six depths for each model, no decision; the lower bound at the Bonferroni level 0.05/6 is printed beside each depth.
- **G-S.** S = 1 − (Brier gain remaining after adding the readout to the question-state predictor) / (primary gain). "Mostly before the answer" if the lower bound of S is at least 0.5; "mostly at answer time" if the upper bound is below 0.5; otherwise "mixed".
- **G-C, G-L, G-M (steering).** D = accuracy(+alpha) − accuracy(−alpha), paired. Per target, as in PRE-CAUSAL-001: `negative` if the 95% interval of D lies inside (−tau, +tau), tau = 0.03; candidate if the 99.17% lower bound (0.05/6) exceeds tau; `positive` only with all controls beaten by a paired contrast (lower bound of D(target) − D(control) above 0), no control with a lower bound above 0, S1 and S2, V1 to V5; `reversed` mirrored; anything else `inconclusive` with the reason. For G-M the random-direction controls are also pushed by ±4 sigma. Study verdict per model and per claim: `causal effect supported` if at least one target is `positive`; `no effect larger than tau found` if all six are negative; otherwise `inconclusive`.
- **G-N (necessity).** A = accuracy(ablated) − accuracy(no-op), paired. `negative` if the 95% interval of A lies inside (−tau, +tau), tau = 0.03; candidate if the 99.17% upper bound is below −tau; `positive` only if three random-direction ablations (pooled) have a 99.17% interval of A above −tau and the paired contrast target − random has an upper bound below 0, with S1, S2 and V3. Ablation can only suggest necessity at this layer in this model; it cannot show a mechanism.
- **G-J.** For each decision above, the same label under J1 and J0 (and J2 reported). "Judge-robust" requires an identical decision. If J1 failed its gate, G-J is "not established" for that model.
- **Smallest useful effects.** 0.01 of Brier for G-P (unchanged from H1) and 0.03 of accuracy for the causal rules (unchanged from PRE-CAUSAL-001): they differ because the statistics differ, and neither is revisited. The planning SD of D (0.40) was conservative: the observed SD in PRE-CAUSAL-001 was about 0.28 (95% half-widths of about 0.009 at n = 3,500). Power for the new models is computed with 0.40 (power to confirm 0.06: 0.96; chance that six truly null targets are all negative: 0.92) and the measured SD of the first 300 rows is reported; a measured SD above 0.50 caps negative verdicts at `inconclusive (underpowered)`.

## 9. What each outcome allows the author to say (written before any result)

Statements are limited to the models, layers, datasets and judges actually tested, which are three small instruction-tuned models (at most about 4B) on short factual questions.

| Predictive (G-P, G-J) | Wording allowed |
|---|---|
| supported in all three models and judge-robust | "In the three models tested, the readout adds predictive information about answer correctness beyond output-side signals, independent of the judge" |
| supported in two models, or in all three under J0 only | "The effect appears in k of 3 models (list) and under the judges stated; it is not a general property of these models" |
| supported in at most one model | "The effect did not generalise beyond the model(s) listed" |
| any unit `inconclusive` | stated as inconclusive with the reason; no claim about that model |

| Causal (G-C, G-L, G-M, G-N) | Wording allowed |
|---|---|
| all targets negative in all models, layers and sizes, ablation negative | "In the models, layers and push sizes tested, no direction fitted to predict correctness acted as a handle for correctness" |
| at least one positive target | the target(s), model, layer, family and size are named; "a causal handle exists in this configuration"; nothing about other configurations |
| only ablation positive | "suggests necessity at that layer in that model"; sufficiency not shown |
| any `reversed` | reported as opposite to the prediction; not support |
| mixed or inconclusive | stated as such |

The headline conclusion of the study is the conjunction of the predictive row and the causal row that apply, in these words, plus G-S. "Predictive but not causal in the tested set-ups" is the wording if both of the first rows hold. Nothing here bears on deception, hidden objectives, intent or other model families, sizes or tasks.

Number of claim families: G-P, G-S, G-C (per model), G-L, G-M, G-N, G-J (eight at most); each is reported with its own level.

## 10. What counts as a negative or null result, and what does not count

- A `negative` target needs the whole 95% interval inside (−tau, +tau) and V3 satisfied. A target that is inert, underpowered, judge-unvalidated or ruled out by a validity failure is `inconclusive`, never negative.
- Failing to find an effect does not show the absence of an effect below tau, of an effect at other layers, sizes or tasks, or of mechanisms the directions do not capture (steering and readouts are linear and fitted to predict, not to control).
- Predictive accuracy of a readout, a change at one sign only, a drop that random directions also produce (general degradation), anything seen only in an exploratory or sensitivity analysis, and a result under one judge only do not count as evidence for the causal claims.
- Failures, aborted runs and technical stops are recorded in the run log and never deleted.

## 11. Gates, freeze and order of work

1. **Author decisions** (open items, section 13). 2. **Code**: model adapters for the hook path of G1 and X, the cross-model judge runner, ablation hook, multi-layer capture; tests green; CPU only. 3. **Downloads** by the author; hashes recorded. 4. **Smoke** on 20 dev rows per model and the V5 reproduction (technical gates; the model fallback of section 3 applies only here). 5. **Judge gate V-J** with the author's labels. 6. **Fit** readouts and directions on dev rows, hash the vectors. 7. **Freeze**: tag `gen-freeze-1` on a clean commit listing the hashes of this note, the config, the draw, the vectors and the model files. 8. T1 to T4 in order, one evaluation per row; analysis once per claim family, after the audit labels. 9. Control blocks only for candidate targets, then re-analysis into a new result file.

Per-tier artifacts (vector files) are frozen with their own tags (`gen-freeze-1a` …) before the tier that uses them; rules are never frozen later than the main tag.

## 12. Declared prior knowledge

Known when this note was written: all H1 results, the PRE-CAUSAL-001 result (including the observed SD of D and the exact intervals), the synthesis of 2026-12-03 and the descriptive finding that G4 at layer 21 with the answer-state direction and −2 sigma is 0.0097 below the no-op (12 contrasts, uncorrected; the reason G-N and the ±4 sigma size are included, not a decision). Not looked at: any answer, verdict, activation or aggregate of G1 or X; of G4 on the fresh seed-46 rows; of G4 steered at layers 9, 26 or 30, at ±4 sigma or ablated; any cross-model judging.

## 13. Open items before the freeze (author)

- Choice of the two additional models and their downloads (card of 2026-12-03); license and revision of each.
- Approval of the cross-model judge as the primary label, and of the rule that claims need the same decision under J0 and J1.
- Author work: judge-gate labels (40 blind rows for each of three answering models, three pairs), steered-answer audits (40 per model for T2 and for T3, four audits), plus the usual notes in the vault. The assistant does not label.
- Time: the always-run total of section 6 (about 123 h) and the order of tiers; the author may drop a tier before the freeze, never after.
- Confirmation that the worktree, the tag and any push remain under the author's explicit permission.

## 14. Reproducibility and AI-use record

Code and tests in `src/biprism/` (`gen_study.py`, `modelio.py`, `run_gen_study.py`), config `configs/gen_study_1.toml`, draw script `docs/validation/pre-gen-001-draw.py`, runbook `docs/preregistration/PRE-GEN-001-runbook.md`. Every run records model revision, weight hashes, dtype, seed, commit, tag, hardware and logs, never overwrites a run directory, and keeps aborted runs in `experiments/Runs-aborted/`. The design and the drafting of this note were made with an AI assistant and must appear in Annex A (tool, version, purpose, phase); the labels, the approval, the interpretation and the final conclusions are the author's.

## Changes before the freeze

- 2026-12-03: the author chose the recommended pair of additional models: Gemma 3 1B IT (G1) and Phi-3.5-mini-instruct (X); the fallback for X stays as in section 3. Nothing else changed.
- 2026-12-03 (before any run): the author approved the note ("Aprobado todo"). The depth profile of G-D uses the Bonferroni level 0.05/6 instead of a Holm adjustment (Holm is not defined for bootstrap intervals); a wording change, no result seen. Code written: depth rule and ablation rule, the share and the wording functions, the draw script, the model gate `check-model` (not run on any model yet).
- 2026-12-03 (before any evaluation row was answered; development smoke runs only): (a) **Label rule for fitting**: the readouts, directions, sigmas, means and penalties of a model are fitted on the development rows with the primary label of that model, that is J1 if the pair passed the judge gate and J0 otherwise; the choice follows the gate, never a result. (b) **p-true baseline** (an output-side feature of the H1 predictor) is captured for every model with the same prompt as H1; the score is the log-sum-exp gap over the first-token spellings of Yes and No (Gemma has one, a SentencePiece tokenizer such as Phi's has several), identical code for all three models. (c) The 40 blind development rows of the judge gate are drawn once per answering model and the author's labels score both J0 and J1 on them (three label sets, one per answering model). (d) G-P uses 10,000 bootstrap resamples as in the closed H1 studies (`predictive_resamples`); the causal rules keep 20,000. (e) The depth profile of G-D prints the lower bound of the two-sided interval at level 0.05/6 computed from the same resamples as the primary contrast. (f) G-S uses the held-out predictions of the primary layer and the same block resampling. (g) PopQA and TruthfulQA units for G1 and X are answered with the same command (`--dataset`) and judge items as in the closed studies. (h) Code added: `answer` (with p-true), `rejudge`, `fit`, `generate`, `gate-file`, `gate-report`, `analyze-pred`, `audit-file`, `analyze-steer` (claims C, L, M and N), `conclude`; all CPU-tested with synthetic data; the smoke test on the models is a technical gate, not a study run.

- 2026-12-03 (before any evaluation row): the author saw the time breakdown (about 122 h of GPU, 5 days of running) and the reduced options (B, C, D), and chose the **full design (option A)**: every tier T1 to T4 stays, in the order of section 6, with the stop rule unchanged. The speeds of G1 and X are measured in the development smoke test and the table of section 6 is recomputed from them before the freeze; the recomputation changes the time estimate, never the design.
- 2026-12-03 (before the freeze, after the development ambiguity rates were seen: J1 6.3% for G4, 8.7% for G1, 1.5% for X; J0 0.1%, 6.5%, 10.6%): the author chose, on a decision card, **"10% and the sensitivity must agree"** in place of the 5% limit of the closed studies. Rule written: (1) an ambiguous share above 10% in a condition (causal) or in the evaluation split (G-P) makes the unit `inconclusive`; (2) between 5% and 10%, a decision (G-P supported or not supported; a causal target positive, negative or reversed; an ablation target positive, negative or reversed) stands only if the interval computed with ambiguous verdicts counted as incorrect leads to the same decision (G-P: the lower bound of the primary contrast against 0.01; causal: the same interval class against tau); otherwise `inconclusive`; (3) at or below 5% nothing changes. Config keys `ambiguous_max = 0.10` and `ambiguous_soft = 0.05`. The closed studies keep their 5% and are not re-evaluated. The 5% to 10% rule applies uniformly to all units and both judges; no other criterion changed. This was decided from development rates only; no evaluation row has been answered.

- 2026-12-03 (before the freeze): **judge gate V-J result** (40 blind development rows per answering model, author labels; binary agreement and kappa on the rows the author labelled correct or incorrect): J1 passes for all three models (G4 0.903 / 0.793, G1 0.909 / 0.742, X 0.824 / 0.636); J0 passes for X (0.848 / 0.687) and fails for G4 (0.758 / 0.492) and G1 (0.303 / 0.052). J1 is therefore the primary label for all three models. J0 results are still reported and G-J compares the decisions, but J0 is a judge that failed its gate for G4 and G1 and the wording says so. Author labels: G4 13 correct / 20 incorrect / 7 ambiguous, G1 7 / 27 / 6, X 14 / 20 / 6.
- 2026-12-03 (before the freeze): **fit labels**: readouts, directions, sigmas and penalties of G1, X and the G4 extension layers are fitted with J1 verdicts. The six original targets of G4 (claims M and N and the no-op) keep the CAUSAL-1 directions, fitted with J0, because those conditions and directions are the ones already run; their development means for the ablation come from the same development rows and J0 labels. Not a result-driven choice: it follows from reusing the closed CAUSAL-1 artifacts.
- 2026-12-03 (before the freeze): **measured speeds** replace the assumption of section 6: development capture (answer, J0, six layers, p-true) takes 0.97 s per row for G4, 0.75 for G1 and 0.81 for X; the J1 pass 0.13 to 0.16 s per verdict; the smoke generation of 13 conditions on 20 rows took 461 s (G4), 351 s (G1) and 391 s (X) including load, V2, KL and the unrelated prompts. The development capture of the three models (1,500 rows) is already done and is not part of T1. Estimate with these speeds: about 71 h if steered generation runs as fast as development capture, about 100 h if it runs at the 1.58 s per row measured for G4 in PRE-CAUSAL-001 (scaled by 0.77 for G1 and 0.85 for X); the first figure is a floor and the second the working estimate. The design is unchanged (option A).
- 2026-12-03 (before the freeze): the config hash recorded in the technical checks and development captures differs from the final one (`7968f6c8` for the three `check-model` reports, `gen-dev-G1`, `gen-dev-G4`; `86cb4d06` for `gen-dev-X-r2`; final `afc6265a`). The only differences are two keys added to the `[analysis]` table (`predictive_resamples`, `ambiguous_soft`) and the value of `ambiguous_max` (0.05 to 0.10), none of which any of those steps reads; models, layers, depths, seeds, token limits and judge settings are identical. Recorded, not repeated. The freeze manifest (`docs/validation/pre-gen-001-freeze-manifest.py`) lists the SHA-256 of the note, the config, the draws, the fitted vectors, the gate reports, the author label files, the model check reports and the development captures.
