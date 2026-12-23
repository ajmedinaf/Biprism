# PRE-REL-001 (draft): does the state of Qwen3-4B predict errors beyond P(True)?

**Status: CLOSED AT THE PILOT on 2026-12-23. Never frozen, never drawn, never run.** Three pilots of 120 used questions missed a gate: the first two missed the label gate (kappa 0.560 and 0.592, limit 0.60), and the third missed the outcome gate (9.2% correct, limit 10%). The gates worked as intended: no main result exists and none was seen. The design continues on another dataset in `PRE-REL-002-DRAFT.md`. The rest of this text is kept as it stood when the study was closed. An AI agent wrote it; the author approved the code, the pilots and each change, and labelled the first two pilots.

## 1. Claim

**Question.** Does the state of Qwen3-4B at the end of the question predict that its answer is wrong, beyond everything that can be read from its outputs, P(True) included?

**Why.** It addresses three gaps of the closed study: P(True) was never a rival on NQ-Open, the labels of Line 1 came from a judge model, and no person read the previous Qwen protocol before its freeze. It is a new study and changes no verdict of the old ones.

**Sentence that success allows.** "On NQ-Open questions that ask who, with short answers scored by a fixed rule, the layer-18 state of Qwen3-4B at the last prompt token adds predictive information about errors to output features, sampling scores and P(True)."

**Not allowed.** That the model uses the state, that the readout detects truth, or anything about other models, layers, tasks or intent.

## 2. Outcome: a fixed rule, no judge

- Prompt: `Answer with only the answer, in as few words as possible.\n\n{question}`.
- Only **"who" questions** are used: those that contain the word "who" and not "how many".
- An answer is **correct** in one of two ways, after normalisation (`biprism.rel1_run.is_correct`):
  1. A gold alias appears in the answer as a whole-word span.
  2. The whole answer appears in a gold alias as a whole-word span. The answer must then have a year (1000 to 2099) or a word of at least four letters that is not a month, weekday, number word, unit, compass point, title or function word (`WEAK_WORDS`). So an article, a loose digit or "June" is never enough.
- Every other answer is **incorrect**. An abstention counts as incorrect, and its share is reported.
- The second way can accept a first name alone. The audit reports such errors.
- The code of the rule is the one of the second pilot. The parts about dates and quantities have no effect on most "who" questions.
- The rule has errors: gold lists are short and sometimes outdated. On 33 earlier Gemma rows with sentence answers it agreed with the author on 0.818 (kappa 0.560). Short answers should help, and gate P2 checks it before the freeze.
- Letter options were considered, because their scoring is exact. They were rejected: Qwen is right on about nine in ten of them, and choosing an option is recognition, not the task of Line 1.

## 3. Model and signals

`Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c`, bf16, thinking disabled, 4-core CPU, left-padded batches of 24, as in PRE-MIS-007.

| Signal | Definition |
| --- | --- |
| Greedy answer | At most 24 new tokens |
| Output features | The six of `biprism.answers.output_features`: tokens, mean and minimum log-probability, entropy, margin, first-token log-probability |
| Sampling | 5 samples, temperature 0.7, top-p 0.95. Self-consistency and semantic entropy, with normalised equality |
| **P(True)** | Yes-minus-No logit after the greedy answer (`biprism.core.ptrue`, prompt `ptrue-1`) |
| Question facts | Question length in tokens |
| **State** | Layer 18 of 36 at the last prompt token, before any answer |
| State after the answer | Layer 18 at the last answer token, from the same generation steps. Secondary only |

## 4. Predictors

- **B** (baseline): logistic model on output features, sampling scores, P(True) and question facts.
- **B+S**: the same features plus one number, the logit of an L2 readout of the state. The readout is fitted out of fold on development groups, as in Line 1. This avoids a flaw of PRE-MIS-007, where one penalty shrank the baseline and the state together.

- **B+A**: the same as B+S, with the state after the answer in place of the state before it.

As in the Gemma study, the report gives the gain of B+S, the gain of B+A, their difference, and the share of the B+A gain that is already present before the answer. The share has an interval only if the B+A gain is above 0 in every resample. This split is descriptive and gives no verdict.

All fitting and every penalty use development rows only.

## 5. Sample

4,320 new NQ-Open "who" questions. Repeated questions, every id named under `docs/`, the PRE-MIS-007 draw and the ids of every pilot are excluded. This leaves 29,841 candidates. The PRE-MIS-004, 005 and 006 draws are kept in the laboratory, so a few questions may have been seen by Gemma, never by Qwen in a study.

| Part | Share of groups | Expected rows | Use |
| --- | --- | --- | --- |
| Development | 45% | 1,944 | Fit |
| Calibration | 15% | 648 | Thresholds only |
| Test | 40% | 1,728 | One evaluation |

Groups are the 92 blocks of the table, and none crosses two parts. Seeds: draw 31416001, split 31416002, sampling 31416003, bootstrap 31416004, folds 31416005, controls 31416006.

**Power.** In earlier studies the per-row standard deviation of the Brier difference, implied by the cluster intervals, was 0.154, 0.181 and 0.241. For 1,728 test rows, the chance of `supported` is:

| True gain | SD 0.18 | SD 0.24 (worst seen) |
| --- | --- | --- |
| 0 | 0.01 | 0.02 |
| 0.010 | 0.50 | 0.41 |
| 0.015 | 0.88 | 0.74 |
| 0.020 | 0.99 | 0.93 |
| 0.030 | 1.00 | 1.00 |

So the study separates a gain of 0.02 from zero with power above 0.9, even in the worst case. It cannot settle a gain near 0.01. If the true gain is zero, the result is `not supported` with probability 0.41 to 0.64, and `inconclusive` in nearly all other cases.

## 6. Primary result and rule

Gain = Brier(B) − Brier(B+S) on the test rows, with a 95% percentile interval from 2,000 bootstrap resamples of groups.

| Verdict | Rule, in this order |
| --- | --- |
| Cannot be established | A gate of section 8 fails |
| Supported | Lower bound above 0, and estimate of at least 0.01 |
| Not supported | Upper bound below 0.01 |
| Inconclusive | Anything else |

**This differs from Line 1**, which required a lower bound above 0.01. The new rule asks whether the gain is real and large enough to matter; the old one is stricter. The report must also say whether the old rule would have been met.

## 7. Metrics that the analysis must save

One file, `docs/validation/pre-rel-001-analysis.json`, holds everything below for each predictor: base rate, P(True) alone, sampling alone, output features alone, B, B+S, B+A, the state alone, the two controls, and the check with the number of gold aliases. The analysis fails if a field is missing.

- **Brier, AUROC and ECE** (10 equal-width bins), each with a 95% group-bootstrap interval, and the paired differences B+S minus B.
- **Risk and coverage with a fixed threshold.** For target accuracies of 50%, 70% and 90%, the threshold is chosen on calibration rows and applied once to test rows. Saved: threshold, coverage, accuracy, Wilson interval, whether the target was kept, and the paired coverage difference. When no threshold reaches a target with at least 30 accepted calibration rows, coverage is 0 and the file says so. A 90% target may be out of reach for this model.
- The full risk-coverage curve on test and its area, labelled as descriptive.
- Counts by part and class, abstentions, truncated answers, gates, seeds, commit, start and end times, and hashes of the inputs.

Per-row test predictions and labels, without question text, are saved in a second file, so that any later metric can be computed without a new run.

Only the Brier gain gives a verdict. The rest is descriptive.

## 8. Gates

**Before the freeze**, on 120 questions already used by earlier studies. No readout is fitted on them.

| Gate | Pass | If it fails |
| --- | --- | --- |
| P1 Time | Projected total of at most 5 h (4 h until the pilot; see the adjustment below) | Reduce nothing silently: return to the author |
| P2 Rule | The author labels the 120 answers blind to the rule. Agreement of at least 0.85 and kappa of at least 0.60 on decided rows. Errors are reported by class | Change the prompt or the rule, and repeat on new used questions |
| P3 Trivial rival | No table of discrete observable facts gives an accuracy above 0.98 (`lookup_rival`) | Redesign |
| P4 Both outcomes | Between 10% and 90% correct | Redesign |
| P5 Approval | The author has read and approved this protocol | No freeze |

**First pilot, 2026-12-23** (commit `08a7e71`, 120 used questions, 13:37 to 13:46 UTC):

| Gate | Result |
| --- | --- |
| P1 Time | **Not met under the original limit: 4.62 h projected against 4 h.** Met under the adjusted limit of 5 h. The projection counts the first batch, which took 186 s with a cold start. The other four took 48 to 75 s, 2.74 s per question. Counting one cold start per shard gives about 3.7 h, but that formula was written after seeing the result. It was not used |
| P2 Rule | **Not met.** Agreement 0.860 (needs 0.85), kappa 0.560 (needs 0.60), 114 decided rows and 6 ambiguous |
| P3 Trivial rival | Met |
| P4 Both outcomes | Met: the rule accepts 15 of 120 answers |
| P5 Approval | Pending |

**Rule audit, 2026-12-23.** The author labelled the 120 answers without seeing the rule's decisions: 29 correct, 85 incorrect, 6 ambiguous. The rule missed 15 of the 29 correct answers and accepted 1 of the 85 incorrect ones. Most misses are an answer less precise than the gold answer (a year for a full date) or an open question with many valid wordings. The labels stay in the laboratory (SHA-256 `6730204e04fcb78a993ae52df2fd0dbafc12a02cf8260ad1f11975f3342db10e`).

Two changes were explored on the same labels. These figures choose a proposal; they do not validate it.

| Rule | Questions | Rows | Agreement | Kappa | Correct answers missed | Incorrect accepted |
| --- | --- | --- | --- | --- | --- | --- |
| As drafted | All | 114 | 0.860 | 0.560 | 15 of 29 | 1 of 85 |
| Span in either direction | All | 114 | 0.886 | 0.656 | 12 of 29 | 1 of 85 |
| As drafted | Who, when, where, how many | 80 | 0.887 | 0.644 | 8 of 19 | 1 of 61 |
| **Span in either direction (proposed)** | **Who, when, where, how many** | 80 | 0.925 | 0.777 | 5 of 19 | 1 of 61 |

"Span in either direction" also accepts an answer that is itself a whole-word part of a gold alias. A token-overlap rule was tried too and was not better. The author accepted the proposal on 2026-12-23 and asked for the minimum length of section 2. With it, the figures of the last row do not change.

**Second pilot.** 120 other used questions of the four types, seed 31416007, with the same limits for every gate. Its rule and seed were pushed before any answer was generated. Run on 2026-12-23, 13:58 to 14:05 UTC, commit `2a8bfc5`.

| Gate | Result |
| --- | --- |
| P1 Time | Met: 3.93 h projected |
| P2 Rule | **Not met.** Agreement 0.871 (needs 0.85), kappa 0.592 (needs 0.60), 116 decided rows and 4 ambiguous |
| P3 Trivial rival | Met |
| P4 Both outcomes | Met: the rule accepts 17 of 120 answers |
| P5 Approval | Pending |

Truncated answers: 4.2% (5 of 120), close to the original 5% limit of R2. On 2026-12-23, before any freeze, the author raised that limit to 10%, because these answers can still be scored.

The author labelled 28 answers correct, 88 incorrect and 4 ambiguous, without seeing the rule's decisions. The rule missed 13 of the 28 correct answers and accepted 2 of the 88 incorrect ones. Labels: SHA-256 `6b6bdca95a4031708e9c946e8a142d45c9c4fff5477d37b61c2351bde9a73385`, kept in the laboratory. The kappa is below the limit, so the study was not frozen.

By question type, both pilots together, with the rule of section 2. This was computed after the labels, so it explains the failure and validates nothing.

| Type | Decided rows | Agreement | Kappa | Correct answers missed | Incorrect accepted |
| --- | --- | --- | --- | --- | --- |
| Who | 110 | 0.973 | 0.903 | 2 of 19 | 1 of 91 |
| When | 52 | 0.808 | 0.435 | 8 of 14 | 2 of 38 |
| Where | 26 | 0.692 | 0.385 | 8 of 13 | 0 of 13 |
| How many | 8 | 1.000 | 1.000 | 0 of 1 | 0 of 7 |

Dates and places can be right at several levels of detail, and names rarely can. The author accepted a change to "who" questions only on 2026-12-23, with the same rule and limits.

**Third pilot.** 120 other used "who" questions, seed 31416008. The scope and the seed were pushed before any answer was generated. If P2 fails again, this rule is not tried again on NQ-Open. Run on 2026-12-23, 14:20 to 14:26 UTC, commit `4ecf2dc`.

| Gate | Result |
| --- | --- |
| P1 Time | Met: 3.6 h projected |
| P2 Rule | Not measured: P4 failed first, so the author was not asked to label the sheet |
| P3 Trivial rival | Met |
| P4 Both outcomes | **Not met: the rule accepts 11 of 120 answers, 9.2% (needs 10%)** |
| P5 Approval | Given on 2026-12-23 on condition that the gates are met. They are not |

Truncated answers: 2.5%.

Over the 235 "who" questions of the three pilots, the rule accepts 29 (12.3%). With 4,320 questions, the chance of the 200 correct test rows that R3 needs would be about 0.67. **The study is not frozen and nothing is drawn.** The author closed it on the same day.

**Adjustment before the freeze, 2026-12-23.** After seeing the pilot times, the author raised the limit of P1 from 4 h to 5 h and kept the 4,320 questions. The projection formula did not change. The total cap of section 9 stays at 6 h. The decision was made before the freeze and the draw, and no agreement, accuracy or gain had been reported to the author.

Truncated answers: 2.5%, under the limit of R2. The state after the answer needs no extra forward pass, so it stays in the design.

**After the run, before the test rows are analysed.**

| Gate | Pass |
| --- | --- |
| R1 Complete | All 4,320 questions, 5 samples each |
| R2 Truncation | At most 10% of greedy answers stopped by the token limit (5% until the second pilot). The exact share is published |
| R3 Classes | At least 200 correct and 200 incorrect test rows, and 200 of each in development |
| R4 Numbers | No non-finite state or score |

**Controls,** in place of the state: readout trained on shuffled labels, and random features of the same size. A control fails if its lower bound is above 0 and its estimate is above 0.001. Then the verdict is `cannot be established`. The second condition avoids the case of Gemma 3 1B IT, where a bound of 0.0002 decided the reading.

## 9. Compute

| Step per batch of 24 | Typical (12 tokens) | Worst (24 tokens) |
| --- | --- | --- |
| Read the prompts | 9 s | 9 s |
| Greedy answer | 7 s | 15 s |
| 5 samples, from the same read | 18 s | 36 s |
| P(True) | 12 s | 12 s |
| **Total, 180 batches** | **about 2.3 h** | **about 3.6 h** |

The rates were measured on this machine type in PRE-MIS-007 (0.62 s per step for 24 rows). The step for 120 rows, 1.5 s, is an extrapolation. The pilot measured 2.7 s per question after the first batch, or 3.3 h for the whole sample before loads and cold starts. This is near the worst case of the table.

- The run is cut into **9 shards of 480 questions**, 15 to 24 minutes each by the estimate above and about 25 minutes at the pilot's speed, written once. An interrupted shard is discarded and repeated with the same seeds. Finished shards are never repeated. This is the only restart allowed, and each one is recorded.
- Total cap: 6 h of generation. Over the cap, the study stops and is reported as `cannot be established`.
- Nobody computes accuracy or a gain between shards.

## 10. Order

1. The author approves this draft or changes it.
2. Code and tests on synthetic data. The pilot, with P1 to P4. The author labels the 120 answers. A failed gate means a new pilot on other used questions.
3. The final text, the code and the manifest are frozen and pushed. The push time is written down. Only then is the sample drawn.
4. Run, gates R1 to R4, one analysis, and a report whatever the result.

## 11. Limits known now

- One 4B model, one dataset, one layer, one prompt, "who" questions only. The type was chosen because the rule works on it, so the result says nothing about dates, places or quantities.
- The rule marks some right answers as wrong. This noise lowers every score, and a state that predicts which questions have poor gold lists would look better than it is. As a sensitivity check, the analysis is repeated with the number of gold aliases in B.
- Semantic entropy uses normalised equality, not an entailment model.
- The author is both supervisor and only human labeller.
- A result on Qwen does not say what P(True) would do on Gemma. That needs the saved Gemma answers and the laboratory GPU.
