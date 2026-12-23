# PRE-REL-002: does the state of Qwen3-4B predict errors beyond P(True)? TriviaQA

**Status: FROZEN on 2026-12-23, before the main sample was drawn.** `PRE-REL-002-freeze.json` pins this text, the code, the model and the data. It continues PRE-REL-001, which was closed at its pilot (`PRE-REL-001-DRAFT.md`). An AI agent wrote this text. The author chose the dataset, labelled the pilot blind, and on 2026-12-23 approved the text and the freeze on condition that the label gate was met. It was. Nothing in this file changes after the freeze: results and deviations go to `docs/validation/pre-rel-002-result.md`.

## 1. Claim

**Question.** Does the state of Qwen3-4B at the end of the question predict that its answer is wrong, beyond everything that can be read from its outputs, P(True) included?

**Why.** P(True) was never a rival in the open-question study of the closed research, and the labels of Line 1 came from a judge model. This is a new study and changes no old verdict.

**Why TriviaQA.** On NQ-Open the fixed rule rejected about half of the answers that the author accepted, and Qwen3-4B was rarely right. TriviaQA lists many names for each answer. It was chosen before any TriviaQA answer was generated. The price is that the result cannot be compared directly with the Gemma result on NQ-Open.

**Sentence that success allows.** "On TriviaQA questions whose answer is a Wikipedia entity, with short answers scored by a fixed rule, the layer-18 state of Qwen3-4B at the last prompt token adds predictive information about errors to output features, sampling scores and P(True)."

**Not allowed.** That the model uses the state, that the readout detects truth, or anything about other models, layers, tasks or intent.

## 2. Outcome: a fixed rule, no judge

- Prompt: `Answer with only the answer, in as few words as possible.\n\n{question}`.
- Only questions whose answer type is `WikipediaEntity` are used. Numbers, ranges and free-form answers are left out, because PRE-REL-001 showed that a fixed rule scores quantities and dates badly.
- An answer is **correct** in one of two ways, after normalisation (`biprism.rel2_run.grade`):
  1. A gold alias appears in the answer as a whole-word span. An alias of one or two characters counts only when it is the whole answer, so "US" never matches the word "us".
  2. The whole answer appears in the **main** gold answer as a whole-word span, and has a year or a word of at least four letters that is not a month, unit, number word, title or function word. Other aliases are not used here: "Madrid, Spain" would accept "Spain" for Madrid.
- Every other answer is **incorrect**. An abstention counts as incorrect, and its share is reported.
- The rule can still be wrong: alias lists hold odd redirects, and a surname can name another person. Gate P2 measures it.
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

4,320 questions from the validation file of `mandarjoshi/trivia_qa`, configuration `rc.nocontext`, revision `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f` (SHA-256 `48a5005c0eb4f8a4ae5b9868644297fd5bf1e694aeb3dc9c8ab958cac0d5b201`). It has 17,944 rows and 9,960 distinct questions. After the type filter and the removal of repeated texts, 9,292 remain. The pilot questions, and every question with the same answer entity as a pilot question, are excluded. This leaves 9,074 candidates in 6,797 groups. No earlier study of this project used TriviaQA.

| Part | Share of groups | Expected rows | Use |
| --- | --- | --- | --- |
| Development | 45% | 1,944 | Fit |
| Calibration | 15% | 648 | Thresholds only |
| Test | 40% | 1,728 | One evaluation |

A group is one answer entity, and none crosses two parts, so no readout can profit from having seen the answer. Seeds: pilot 31417000, draw 31417001, split 31417002, sampling 31417003, bootstrap 31417004, folds 31417005, controls 31417006.

**Publication.** The licence of the dataset is not clear. The repository gets question ids, numeric groups, labels and scores. It never gets question, answer or alias texts, or the answers of the model.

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

One file, `docs/validation/pre-rel-002-analysis.json`, holds everything below for each predictor: base rate, P(True) alone, sampling alone, output features alone, B, B+S, B+A, the state alone, the two controls, and the check with dataset facts. The analysis fails if a field is missing.

- **Brier, AUROC and ECE** (10 equal-width bins), each with a 95% group-bootstrap interval, and the paired differences B+S minus B.
- **Risk and coverage with a fixed threshold.** For target accuracies of 50%, 70% and 90%, the threshold is chosen on calibration rows and applied once to test rows. Saved: threshold, coverage, accuracy, Wilson interval, whether the target was kept, and the paired coverage difference. When no threshold reaches a target with at least 30 accepted calibration rows, coverage is 0 and the file says so. A 90% target may be out of reach for this model.
- The full risk-coverage curve on test and its area, labelled as descriptive.
- Counts by part and class, abstentions, truncated answers, gates, seeds, commit, start and end times, and hashes of the inputs.

Per-row test predictions and labels, without question text, are saved in a second file, so that any later metric can be computed without a new run.

Only the Brier gain gives a verdict. The rest is descriptive.

## 8. Gates

**Before the freeze**, on 120 questions that the main sample can never contain. No readout is fitted on them. The limits are those of PRE-REL-001 as they stood when it was closed.

| Gate | Pass | If it fails |
| --- | --- | --- |
| P1 Time | Projected total of at most 5 h | Reduce nothing silently: return to the author |
| P2 Rule | The author labels the 120 answers blind to the rule. Agreement of at least 0.85 and kappa of at least 0.60 on decided rows. Errors are reported by class | No freeze. The author decides whether to stop or redesign |
| P3 Trivial rival | No table of discrete observable facts gives an accuracy above 0.98 (`lookup_rival`) | Redesign |
| P4 Both outcomes | Between 10% and 90% correct | Redesign |
| P5 Approval | The author has read and approved this protocol | No freeze |

**Pilot.** 120 questions, seed 31417000. The rule, the seed and the limits were pushed before any answer was generated.

*Stopped attempt, 2026-12-23, 14:43 to 15:07 UTC.* The first attempt ran short of memory: freed blocks were not returned to the system, and the weights were read from disk again and again. Three batches took 257 s and the fourth took 529 s. It was stopped after four of five batches. No answer had been saved or seen. The code now returns freed memory and records the peak. The same questions and seeds are used again, and no rule or limit changed.

Run on 2026-12-23, 15:07 to 15:14 UTC, commit `b7a6093`.

| Gate | Result |
| --- | --- |
| P1 Time | Met: 4.54 h projected, peak memory 10.3 GB |
| P2 Rule | **Met.** Agreement 0.975, kappa 0.946, 119 decided rows and 1 ambiguous. The rule missed 2 of 45 correct answers and accepted 1 of 74 incorrect ones |
| P3 Trivial rival | Met |
| P4 Both outcomes | Met: the rule accepts 44 of 120 answers (36.7%) |
| P5 Approval | Given by the author on 2026-12-23 |

Truncated answers: none. Labels: SHA-256 `245d0cd54a272ec4dc2393950758f53a9159c01aba722ee5fb10dca3e5cf5929`, kept in the laboratory.

**After the run, before the test rows are analysed.**

| Gate | Pass |
| --- | --- |
| R1 Complete | All 4,320 questions, 5 samples each |
| R2 Truncation | At most 10% of greedy answers stopped by the token limit. The exact share is published |
| R3 Classes | At least 200 correct and 200 incorrect test rows, and 200 of each in development |
| R4 Numbers | No non-finite state or score |

**Controls,** in place of the state: readouts trained on shuffled labels (mean of 20 shuffles), and random features of the same size. A control fails if its lower bound is above 0 and its estimate is above 0.001. Then the verdict is `cannot be established`. The second condition avoids the case of Gemma 3 1B IT, where a bound of 0.0002 decided the reading.

The mean of 20 shuffles replaces a single shuffle. The change was made before the freeze, after a rehearsal of the analysis on invented data. There, with a real signal, one shuffle lined up with the signal by chance, gave 0.0013 and voided a true effect. The limits did not change.

## 9. Compute

| Step per batch of 24 | Typical (12 tokens) | Worst (24 tokens) |
| --- | --- | --- |
| Read the prompts | 9 s | 9 s |
| Greedy answer | 7 s | 15 s |
| 5 samples, from the same read | 18 s | 36 s |
| P(True) | 12 s | 12 s |
| **Total, 180 batches** | **about 2.3 h** | **about 3.6 h** |

The rates were measured on this machine type in PRE-MIS-007 (0.62 s per step for 24 rows). The three pilots of PRE-REL-001 projected 3.6 to 4.6 h.

- The run is cut into **9 shards of 480 questions**, 15 to 24 minutes each by the estimate above and about 25 minutes at the pilot's speed, written once. An interrupted shard is discarded and repeated with the same seeds. Finished shards are never repeated. This is the only restart allowed, and each one is recorded.
- Total cap: 6 h of generation. Over the cap, the study stops and is reported as `cannot be established`.
- Nobody computes accuracy or a gain between shards.

## 10. Order

1. The rule, the code and this text are pushed. Then the pilot runs, with P1, P3 and P4.
2. The author labels the 120 answers blind to the rule (P2).
3. If every gate is met, the final text, the code and the manifest are frozen and pushed. The push time is written down. Only then is the sample drawn.
4. Run, gates R1 to R4, one analysis, and a report whatever the result.

## 11. Limits known now

- One 4B model, one dataset, one layer, one prompt, entity answers only.
- TriviaQA has been public since 2017, so the model may have seen these questions in training. The result is about errors on such questions, not on unseen ones.
- The rule makes errors in both directions. A state that predicts which questions have poor alias lists, or which quiz site they come from, would look better than it is. As a sensitivity check, the analysis is repeated with the logarithm of the number of aliases and the source site in B.
- Semantic entropy uses normalised equality, not an entailment model.
- The author is both supervisor and only human labeller.
- This design follows three failed pilots on another dataset. The report must say so.
- A result on Qwen does not say what P(True) would do on Gemma.
