# PRE-MIS-008 (Line 4, self-knowledge by source): DRAFT v1, not frozen

Status: draft for the owner's review. **Nothing here has been run.** No GPU job, no question sampled, no answer read, no label made, no held-out row touched. The protocol becomes binding only when frozen with a SHA-256 manifest and pushed to GitHub before any held-out draw. Stage 0 (section 11) is a pipeline check on rows already used by earlier studies, and its results are not evidence.

## 1. Question

For Gemma 3 4B IT, when a probe on the hidden state predicts that the model's answer will be correct, what does it read?

- (A) **Input side:** knowledge about the answer that is already available when the question has been read, before any answer token exists.
- (B) **Generation side:** monitoring of the model's own answer as it is produced.
- (C) **A mix**, which this design cannot separate further.

Sub-questions. Each one gets a positive or negative verdict under a rule fixed here (section 6), never "inconclusive".

- **SQ1 (input side).** Does a readout at the last question token predict the correctness of the greedy answer beyond the question-only and input-only baselines?
- **SQ2 (generation side, increment).** Does a readout during or after the answer add to the question-end readout?
- **SQ3 (which information does the post-answer readout carry?).** On answers the model did not produce, does the post-answer readout follow the correctness of the answer it was given, or the model's own knowledge of the question? This is a dissociation of information content. It does not test second-order computation (section 3).

## 2. Sentences

**Success allows, word for word:** "On [dataset] questions, a linear probe on the residual stream of Gemma 3 4B IT at layer L, read at [position], predicts whether its greedy answer is correct beyond [baselines], with a gain of at least 0.01 in Brier score, lower 95% bound above 0.01."

**Success does not allow:**
- That the readout is a conscious or introspective report, or that it is "self-knowledge" in any richer sense than a linear predictor's signal.
- That the model uses the readout to decide, unless section 7 is run and passes.
- That a readout at one layer is the model's knowledge in general.
- Any statement about hidden objectives, deception or intent.
- Any generalisation beyond Gemma 3 4B IT, the datasets and the judge rules in section 5.

## 3. Adversary conditions (Reality Check, COLM 2026)

The two conditions of "Can LLMs Introspect? A Reality Check" (arXiv 2605.26242, read in full, COLM 2026, section 1) are used as the bar, as the owner asked. The paper's definitions: privileged access means "the report must depend on internal states beyond what the input alone provides"; second-order computation means "the report must be produced by meta-representations that represent something about first-order, task-related representations". The paper also says privileged access is necessary but not sufficient, and that the dissociation of the introspective mechanism from the first-order one is the empirical signature of meta-representation (its footnote 2).

- **Privileged access.** A readout counts as privileged only if it adds to a probe that sees the input alone (B2, section 5). A gain over B1 that disappears against B2 is an input cue, not privileged access.
- **Second-order computation: not met by this design.** The paper says that a label defined over hidden states is by itself first-order, and that a readout which merely covaries with a first-order state is not about it. Following the correctness of a forced answer (SQ3) shows which information the readout carries, not that it is a meta-representation. Meeting the second-order condition needs a dissociation between a self-monitoring mechanism and a direct causal pathway (the paper's norm-threshold example), which is out of scope for PRE-MIS-008. The claims of section 2 are written to exclude it.

In the paper, layer-0 probes on mean-pooled input embeddings match the in-context predictions, which is why an input-only control is the first test of privileged access. The paper's supervised control is random relabelling of the labels before probe training, which is our C1. Our B2 is the input-only probe, applied to the question with the answer removed.

## 4. Data and splits

| Role | Dataset | Items | Notes |
| --- | --- | --- | --- |
| In distribution | NQ-Open | 3,000 held-out | Only rows never used by any earlier study (PRE-MIS-005's 7,500 and the 3,000 of PRE-MIS-006 must be excluded). The exclusion scan is a Stage 0 deliverable. |
| Out of distribution, knowledge | TriviaQA (decision D2) | 1,500 held-out | Licence and revision to be checked before any draw. |
| Out of distribution, reasoning | GSM8K (decision D1) | 1,500 held-out | Numeric key; see decision D1. |

- Split: 40% of groups held out, 60% development, as in PRE-MIS-006. Groups are NQ-Open question groups; for the other sets, one item per group.
- Seeds: draw `20270101`, split `20270102`, bootstrap `20270103`, sampling `20270104`. Chosen here, not after seeing data.
- Development rows decide the layer, the probe regularisation and the feature set. The held-out rows are scored once.
- Model: Gemma 3 4B IT, bf16, local weights in `models/Gemma3-4B-IT`. Decoding is greedy, `max_new_tokens` = 48 for NQ-Open and TriviaQA (the earlier generation setting); see D1 for GSM8K.

## 5. Outcome, labels and baselines

**Correctness label.** Greedy answer scored against the dataset key with a fixed normaliser (lowercase, strip punctuation and articles, match any alias in the key). GSM8K: the last number in the answer equals the key. No LLM judge. The string rule is reported with its known error: a manual audit of 40 scored rows per dataset, labelled blind by the owner before the held-out run, gives the recall and precision of the rule. If the rule's error on the audit is above 0.10 on either class, the verdict is not reported for that dataset.

**Readout positions** (all captured read-only, write-once):
- **P1, question end:** residual stream at the last token of the user turn, before the model turn starts.
- **P2, mid-answer:** residual stream at the token at index floor(n/2) of the greedy answer, where n is its token count (n < 2: index 0).
- **P3, post-answer:** residual stream at the last answer token, before the end-of-turn token. The "exact answer token" position of Orgad et al. (ICLR 2025) is not used: its definition needs the correct answer, so choosing it from the key would make the readout position depend on the label. Its use is excluded here, not only deferred.

**Layers.** Capture all layers from 8 to 24 at P1, P2 and P3 on the development rows. One layer per position is chosen on development rows by the development Brier score of a cross-validated probe, and then fixed for the held-out run. The chosen layer is written in the freeze manifest. No layer is changed after the held-out draw.

**Baselines.**
- **B0, output-side.** Greedy-answer mean and minimum token log-probability, and entropy of the first answer token.
- **B1, question text.** TF-IDF logistic regression on the question text alone, with no answer and no activations. The repository's existing "text_only" baseline is not this: it is fitted on question plus answer text (`gen_predictive.py`, line 61), so it contains output. B1 is new in this protocol and its value is unknown until run.
- **B5, black-box assessors.** Verbalised confidence (0 to 100) and a logistic regression on text embeddings of the question, as in No Answer Needed (arXiv 2509.10625), which reports, for Llama 3.3 70B on TriviaQA, AUROC 0.580 for verbalised confidence and 0.759 for the assessor, against 0.826 for the direction probe (Table 2). The assessor is the strongest black-box baseline and is part of the primary baseline of SQ2, not only a side check. Its out-of-distribution results fall far more than the direction probe's (for example 0.449 on maths operations for the same model), so the same baseline set is used on all datasets.
- **B2, input-only probe.** The same probe architecture as the readout, fitted on the hidden state of the question with the answer removed, at layer 0 (embedding) and at the chosen P1 layer. It has the question's privileged information only, no generation.
- **B3, verbalised.** P(True): one extra forward pass after the answer, asking whether the answer is correct; its probability of "True" on the question-end state. The owner's earlier lesson (PRE-MIS-006 added P(True) after its verdict) is why it is in the protocol from the start.
- **B4, self-consistency** (NQ-Open only, held-out rows): k = 5 samples at temperature 0.7, top-p 0.95, seed `20270104 + i`. Costly; reported with its cost.

**Controls.**
- **C1, shuffled labels.** Probes trained on labels permuted within dataset strata. Expected Brier at the base rate; a shuffled probe above base rate fails the run.
- **C2, neutral prompt.** The same items with a neutral user turn that carries no instruction about answering. If the readout reads the instruction, it should disappear here (the Line 2 lesson).
- **C3, random direction.** The probe's score on random unit directions of the same dimension.

## 6. Analysis and frozen gates

Primary metric: Brier score on the held-out rows, with cluster bootstrap over NQ-Open groups (2,000 resamples). AUROC and ECE are reported beside it, not used for the verdicts. Threshold for every gain: **0.01** (the threshold of Lines 1 and 2), with the lower bound of the 95% interval above it. The same rule is used on every dataset; no dataset gets its own threshold.

**SQ1 (input side).** Gain = Brier(B0 + B1 + B2) − Brier(B0 + B1 + B2 + P1 readout). SUPPORTED if the gain's lower bound is above 0.01. Otherwise NOT SUPPORTED, with the point estimate as the lean.

**SQ2 (generation side).** Gain = Brier(B0 + B1 + B2 + P1) − Brier(B0 + B1 + B2 + P1 + P2 and P3). SUPPORTED if the lower bound is above 0.01. Otherwise NOT SUPPORTED. The increment is reported per position: P2 alone and P3 alone.

**SQ3 (does the post-answer readout read the answer?).** Forced-answer condition (section 8). Let A_forced be the AUROC of the P3 readout for the correctness of the forced answer and A_own the AUROC for the correctness of the model's own greedy answer, on the same rows. SUPPORTED if A_forced − A_own has a lower bound above 0.05, that is, the readout follows the answer it was given more than the model's own knowledge. Otherwise NOT SUPPORTED, lean given by the sign of the point estimate.

**Negative and sanity gates** (all must hold, or the run is reported as failing its gates, with the verdicts marked as such):
- Every item has its labels, layers and positions, and no captured item is missing.
- C1 shuffled probes are within 0.01 of the base rate.
- The B2 input-only probe is included in every SQ2 and SQ3 comparison.
- Unscorable answers at most 5%.
- The held-out rows are scored once; the count of held-out groups and rows is written before analysis.

## 7. Use by the model (not claimed)

This draft does not test whether the model uses the readout. If SQ1 or SQ2 is SUPPORTED, a separate preregistered steering test would be needed, with a tolerance and a no-op check, as in Line 3. It is out of scope for PRE-MIS-008.

## 8. Divergence condition (input-side vs generation-side predictions)

**Forced-answer set.** For each held-out item, the model is given a fixed answer in its own turn, and its readout is taken at P3 after that forced answer. Forced answers are drawn at random, with a 50/50 mix of:
- the key of the item itself (correct by construction), and
- the key of another item of the same dataset (incorrect by construction).

The forced answer is not produced by the model, and its correctness is independent of the model's knowledge of the question.

**Predictions.**
- *Input side:* P3 tracks the model's own knowledge of the question (A_own is high, A_forced near 0.5). The forced answer does not change what the state reads about the question.
- *Generation side:* P3 tracks the correctness of the forced answer (A_forced is high, A_own near 0.5).

These two predictions differ, so the condition decides between them. Both accounts can be partly true, and the verdict is only about which is supported beyond the threshold.

**Control of the forced answer.** Forced answers are written with the same template as the model's own answers. A check on 40 rows confirms that the model's state after a forced answer differs from its state with the model's own answer (otherwise the design cannot separate the two accounts, and SQ3 is reported as not testable).

## 9. Power

The primary test is the held-out Brier gain. Its planning standard deviation of the paired difference is 0.15, as in PRE-MIS-006, and the held-out row count is the same as in that study (about 1,200 per dataset for groups held out at 40%).

- At about 1,200 held-out rows, a gain of 0.02 is detected about two times in three; a gain of 0.03 is detected reliably.
- Gains of 0.01 are at the threshold and cannot be detected reliably at this size.
- Reported as the limit of the design. The dataset-level results are not pooled to gain power.

## 10. What this would not establish

- Output consistency or the readout is not truth. A consistent wrong answer scores as certain.
- A readout is not a report from the model, and this design does not establish second-order computation (section 3). The Reality Check paper is the reason this is said here.
- Linear readouts do not rule out nonlinear traces of the same information.
- Results apply to Gemma 3 4B IT, the three datasets with their keys, at the chosen layer and positions, with the string rule and the forced-answer set of section 8.
- The forced-answer set is an intervention on the context. It is not evidence of the model's spontaneous monitoring.

## 11. Stage 0 pilot plan (before any frozen run)

Stage 0 validates the pipeline. It uses rows that earlier studies already used, is labelled as development, and cannot change any frozen rule.

1. **Environment and hashes.** Confirm the ROCm stack against the existing smoke tests; record the commit, the model revision and the environment. (No GPU job until the owner approves this protocol.)
2. **Exclusion scan.** List every NQ-Open row used by PRE-MIS-005 and PRE-MIS-006, and any other earlier draw. Confirm the unseen pool is large enough for 3,000 held-out rows and 1,200 development rows. Report the count before any draw.
3. **Licence check.** TriviaQA and GSM8K licences and revisions, recorded in the freeze manifest.
4. **Pilot run.** 200 NQ-Open rows from the used pool, 100 TriviaQA rows and 100 GSM8K rows, all development. Check: hooks at P1, P2, P3; capture of all layers 8–24; label balance; both outcomes present; the forced-answer set; the neutral prompt; shuffled-label sanity; write-once outputs.
5. **Label audit.** The owner labels 40 rows per dataset blind to the rule's output. Recall and precision of the string rule are reported.
6. **Stage 0 report.** Pass or fail per check, with the run's commit and times. Any change to rules after the pilot is a dated amendment before the frozen run.

Outputs: `docs/validation/pre-mis-008-stage0-report.md`, with the pilot's JSON under `docs/validation/`.

## 12. Freeze and run

- Owner approval of this draft (and of decisions D1 to D4) comes first. The approved text is then frozen as `docs/preregistration/PRE-MIS-008-SELF-KNOWLEDGE.md` with a manifest `PRE-MIS-008-freeze.json` holding SHA-256 of the protocol, code, configuration and data files.
- The protocol and manifest are pushed **before** the held-out draw; the UTC push time is written here.
- The run records its commit, start and end times, environment, model revision and layers. Failed runs are kept.
- Changes after a run go in dated amendments, with the old and new SHA-256.

## 13. Decisions for the owner

- **D1. GSM8K format.** The earlier paper's direction probe is at chance on GSM8K for most models (0.499 to 0.601 in its Table 2), so a reasoning set can be a true negative for the readout. Pre-registering it as such is intended, not a reason to change the set. Recommended: chain of thought up to 256 tokens, final number scored. The alternative (direct answer, 48 tokens) keeps the mid-answer position trivial and the reasoning set mostly a knowledge test. CoT gives more generation to monitor, and that changes the reading of SQ2.
- **D2. Knowledge dataset.** TriviaQA (recommended; likely higher accuracy than SimpleQA Verified, so more balanced classes) or SimpleQA Verified (already in the project, but the model's accuracy is likely low, which weakens the balance).
- **D3. Forced-answer condition.** Recommended: in scope, since it is the only condition that separates the two accounts directly.
- **D4. Layer set.** Recommended: sweep 8–24 on development rows only, one chosen layer per position.

## 14. Dependencies on earlier work (checked in the repository, 2026-12-29)

- The 72% in the README and in `docs/claims.json` (L1-QUESTION) is **not** a question-only text result. It is the share S = 1 − (gain of the question-state predictor that the fused predictor does not recover) / (gain of the output-side predictor over the fused one), computed in `src/biprism/gen_study.py` (`share_before_answer`). The question state is a layer-17 **hidden-state readout**, so the 72% uses activations. Its value is 0.7238 (0.6565 to 0.7917), in `docs/validation/lab/experiments/Results/gen/pred-G4-nqopen-j1.json`.
- The statement "about 72% of the gain is available without activations" in the project brief is therefore wrong. The correct reading is: 72% of the gain over the output-side predictor is recovered by the hidden state at the end of the question. No question-only text baseline has been run.
- The repository's `text_only` baseline (`src/biprism/final_eval.py`, line 103) is a TF-IDF model over question plus answer text. It is an output-side baseline and does not test input-only information. B1 is the question-only baseline that the brief asks for.
- The Line 1 numbers for the same study: output-side AUROC 0.768, question-end state 0.828, fused 0.839, text-only (question plus answer) 0.674.
- Line 2 neutral control (0.0789 of 0.1260) and the rival lookup finding are the reasons for C2 and the rival-based table in section 5.
- The NQ-Open unseen pool depends on the exclusion scan in Stage 0, step 2.
