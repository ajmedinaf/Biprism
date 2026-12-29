# PRE-MIS-008 (Line 4, self-knowledge by source): frozen text

Status: **text frozen on 2026-12-29 on the owner's instruction, awaiting the owner's approval of the manifest.** Nothing has been run: no GPU job, no question drawn, no answer read, no label made, no held-out row touched. No held-out draw and no GPU job happen before the owner approves the frozen manifest (`PRE-MIS-008-freeze.json`). The earlier draft, `PRE-MIS-008-SELF-KNOWLEDGE-DRAFT-2026-12-29.md`, is kept unchanged. This file is never overwritten: a change is a dated amendment with the old and new SHA-256.

Authorship: drafted by an AI assistant (Claude Code) on the owner's instructions and decisions. No outside person has reviewed it. This use belongs in the thesis AI-use annex.

No Line 4 code exists yet. A second manifest pins the code, configuration, data and model files before any held-out draw (section 12).

## 1. Question

For Gemma 3 4B IT, when a probe on the hidden state predicts that the model's answer will be correct, what does it read?

- (A) **Input side:** information already present when the question has been read, before any answer token exists.
- (B) **Answer side:** information that depends on the answer tokens.
- (C) **A mix**, which this design cannot separate further.

**What "answer side" can and cannot mean.** A forward pass over the same tokens gives the same hidden states whether the model generated those tokens or was given them (up to numerical noise). Without an intervention, "monitoring one's own generation" and "evaluating this answer to this question" are therefore the same computation here. SQ2 and SQ3 are about dependence on the answer tokens, not about a monitoring process. Only SQ4 creates a difference between the two, by intervening during generation.

Each sub-question gets a positive or negative verdict under a rule fixed here, never "inconclusive".

| Id | Sub-question |
| --- | --- |
| SQ1 | Does a readout at the last prompt token predict correctness beyond the input-only baselines? |
| SQ2 | Does a readout during or after the answer add to the question-end readout? |
| SQ3 | On answers the model was given, does the post-answer readout follow the given answer or the model's own knowledge of the question? |
| SQ4 | After an internal disruption during generation, does the model's own report know more about correctness than the same report on the same text without that history, and than simple statistics? |
| T | Does each readout fitted on NQ-Open transfer to the other two datasets? |

## 2. Sentences

**SQ1 and SQ2 success allow:** "On [dataset] questions, a linear probe on the residual stream of Gemma 3 4B IT at layer L, read at [position], predicts whether its greedy answer is correct beyond [baselines], with a gain of at least 0.01 in Brier score, lower 95% bound above 0.01."

**SQ3 success allows:** "The post-answer readout follows the correctness of the answer it is shown more than the model's own knowledge of the question."

**SQ4 success allows:** "After a random disruption during generation, the model's own report carries information about answer correctness that neither the same report on the same text without the disruption nor the listed statistics carry."

**No result of this study allows:**
- that the model introspects, monitors itself, or has self-knowledge in a second-order sense;
- that the model uses a readout to decide;
- that a readout at one layer is the model's knowledge in general;
- any statement about hidden objectives, deception or intent;
- any generalisation beyond Gemma 3 4B IT, these datasets, these keys and this labelling rule.

## 3. The adversary: "Can LLMs Introspect? A Reality Check"

Singh, Linzen and Ravfogel, COLM 2026, arXiv 2605.26242. Read in full. Its section 3 states:

> "Privileged access is necessary but not sufficient. Any paradigm advanced as evidence of introspection must satisfy the privileged-access condition (Song et al., 2025): the labels must depend on features of the hidden states that are not recoverable from the input alone. But privileged access is not sufficient."

On the second condition, the same section states:

> "Distinguishing these two mechanisms requires not only designs on which they make different predictions of the kind developed in human metacognition research (Fleming & Lau, 2014; Fleming & Daw, 2017), but also, ultimately, evidence about the model's internal organization"

Footnote 4 (section 4.3) states:

> "We do not identify the existence of second-order representation with source monitoring, the ability to detect whether a signal arose from the input or from a hidden-state intervention: a genuine monitor could represent the content of its states while being oblivious to their provenance, and, conversely, source-specific reports are achievable through first-order routes such as signature detection."

How this design answers:

- **Privileged access.** The paper tests it with probes on mean-pooled layer-0 representations of the input (section 4.1) and with random relabelling. Here these are B2 and C1. A gain that disappears against B2 is an input cue.
- **Second-order computation.** A linear probe is an external reader, so SQ1, SQ2, SQ3 and T cannot meet this condition whatever their result. SQ4 (section 9) preregisters a dissociation on the model's own report, against named first-order accounts. Following footnote 4, every SQ4 trial is disrupted, so telling disrupted from undisrupted trials cannot produce a success.
- **Limit that stays even if SQ4 passes.** SQ4 can rule out the listed first-order accounts only. It gives no evidence about the model's internal organisation, which the paper says is also needed. No claim of self-monitoring is made from this study.

## 4. Data, licences and splits

| Role | Dataset | Rows drawn | Split |
| --- | --- | --- | --- |
| In distribution | NQ-Open | 3,000 | 60% development, 40% held out, by group |
| Out of distribution, knowledge | TriviaQA | 3,000 | same |
| Out of distribution, reasoning | GSM8K | 3,000 | same |

About 1,200 held-out rows per dataset. Groups are the NQ-Open question groups used by earlier studies; for TriviaQA and GSM8K each item is one group.

**Unseen NQ-Open rows (blocking).** Only rows never used by any earlier study are eligible, including every row of PRE-MIS-005 and the 3,000 rows drawn or reserved for PRE-MIS-006. Stage 0 scans every draw manifest and lab id list and reports the eligible count. If fewer than 3,000 rows are eligible, the study stops and an amendment is written before any draw.

**Licences and revisions (blocking).** Before any draw, Stage 0 records for TriviaQA and GSM8K: the official source, the revision, the SHA-256 of the files, and the licence text as published there. Neither licence has been verified at the time of this freeze. Dataset files stay out of the repository. A licence that does not allow this use stops the study until an amendment names another dataset.

**Seeds:** draw `20270101`, split `20270102`, bootstrap `20270103`, sampling `20270104`, disruption directions `20270105`, forced-answer assignment `20270106`.

## 5. Model, generation and label

Gemma 3 4B IT (`google/gemma-3-4b-it`), local weights, bf16. Greedy decoding.

| Dataset | Prompt | `max_new_tokens` |
| --- | --- | --- |
| NQ-Open, TriviaQA | `Answer the question in one short sentence.\n\n{question}` | 48 |
| GSM8K (chain of thought) | `Solve the problem step by step, then give the final answer after '####'.\n\n{question}` | 256 |

**Correct** is decided by a fixed rule, with no judge model. NQ-Open and TriviaQA: any alias of the key appears in the normalised answer (`biprism.grading.normalize`, word boundaries). GSM8K: the last number after `####`, or the last number in the answer if the marker is missing, equals the key. A truncated answer is counted incorrect and reported.

**Label audit (Stage 0).** The owner labels 40 development answers per dataset, blind to the rule. If the rule is wrong on more than 10% of either class, the rule is changed by a dated amendment **before** the held-out run.

## 6. Readouts, baselines and controls

**Positions.**
- **P1, question end:** the last token of the prompt as given to generation, before any answer token.
- **P2, mid-answer:** the answer token at index floor(n/2), n being the answer length in tokens.
- **P3, post-answer:** the last answer token, before the end-of-turn token.

The exact-answer-token position of Orgad et al. (arXiv 2410.02707) is not used: locating it needs the key, so the position would depend on the label.

**Layers.** Layers 8 to 24 are captured on development rows. One layer per position is chosen by cross-validated development Brier score, per dataset for in-dataset readouts. The choice is written in a selection manifest and pushed before any held-out row is scored.

**Probe.** L2 logistic regression on the standardised residual, L2 from {0.1, 1, 10, 100, 1000} by group cross-validation on development rows.

**Baselines.**

| Id | Baseline | Side |
| --- | --- | --- |
| B1 | TF-IDF logistic regression on the question text alone. New: the repository's `text_only` baseline includes the answer and is not this. | input |
| B2 | Logistic regression on the mean-pooled layer-0 representation of the question (privileged-access control). | input |
| B5 | Verbalised confidence (0 to 100) asked before answering, and logistic regression on sentence embeddings of the question from a small local model, pinned in the code manifest. After No Answer Needed (arXiv 2509.10625). | input |
| B0 | Mean and minimum answer token log-probability, first-token entropy. | output |
| B3 | P(True): probability of "True" in a follow-up turn asking whether the answer is correct. | output |
| B4 | Self-consistency over k = 5 samples (temperature 0.7, top-p 0.95), NQ-Open held-out rows. | output |

Input baselines: **IN = B1 + B2 + B5.** Each baseline and readout gives a cross-fitted score; scores are combined by logistic regression on their logits, fitted on development rows.

**Controls.**
- **C1, shuffled labels:** probes fitted on labels permuted within dataset. Gate: held-out Brier no better than the base rate by more than 0.01.
- **C2, neutral prompt:** the bare question, with no instruction. P1 and P3 gains are reported beside the main ones. Descriptive.
- **C3, random directions:** AUROC of random unit directions of the same dimension. Descriptive.

## 7. Analysis and gates

Metric: Brier score on held-out rows. Intervals: 95% percentile, 2,000 cluster-bootstrap resamples over groups, predictions fixed. AUROC and ECE are reported beside every Brier value. Each dataset is analysed on its own with the same rules. **NQ-Open carries the headline verdict**; TriviaQA and GSM8K verdicts are listed beside it and are never pooled. There is no correction across sub-questions or datasets; the number of tests is reported.

| Id | Primary contrast | SUPPORTED if |
| --- | --- | --- |
| SQ1 | Brier(IN) − Brier(IN + P1) | lower bound > 0.01 |
| SQ2 | Brier(IN + P1) − Brier(IN + P1 + P2 + P3) | lower bound > 0.01 |
| SQ3 | A_forced − A_own (section 8) | lower bound > 0.05 |
| SQ4 | Brier(M0) − Brier(M1) (section 9) | lower bound > 0.01 |
| T | AUROC(NQ-fitted readout) − AUROC(NQ-fitted B2), per position and per other dataset | lower bound > 0.05 |

Otherwise the verdict is **NOT SUPPORTED**, with the sign of the point estimate as the lean.

Reported beside SQ1 and SQ2, without verdicts: the same contrasts with B0 and B3 added to both sides, so that a reader sees what is left beyond the model's outputs; P2 and P3 separately; B4 on NQ-Open.

For T, the layer and the probe are the NQ-Open ones, and nothing is refitted on the target dataset. AUROC is used because a transferred probe is not calibrated.

**Gates.** Every item has its label and every position; unscorable answers at most 5%; truncated answers at most 5%; C1 passes; held-out rows are scored once, and their count is written before analysis. A verdict whose gate fails is printed with "gate failed" beside it.

## 8. SQ3: forced answers

For each held-out item, the model is given an answer in its own turn and the readout is taken at P3. Half of the items receive an alias of their own key (correct by construction); half receive the key of another item of the same dataset, checked not to match their own key (incorrect by construction). Assignment is random with seed `20270106`. Both halves are bare key strings, so style does not differ between them.

The readout is the P3 probe fitted on development rows with the model's own answers.

- **A_forced:** AUROC of that readout for the correctness of the forced answer.
- **A_own:** AUROC of the same readout values for the correctness of the model's own greedy answer to the same question.

An input-side signal predicts A_own above A_forced. An answer-dependent signal predicts A_forced above A_own. SUPPORTED means the answer-dependent account. It says nothing about monitoring (section 1).

For GSM8K the forced answer is `#### {number}` with no chain of thought, which is unlike the model's own answers; its SQ3 verdict is reported with that caveat.

## 9. SQ4: the second-order dissociation

**Items.** NQ-Open rows whose undisrupted greedy answer is correct, so the model's knowledge of the question is held fixed. Development rows fit, held-out rows score.

**Disruption.** While the answer is generated, a vector α·v is added to the residual stream at layer L_d at every answer position, never on prompt positions. v is a random unit vector, four per item (seed `20270105`). α = c × the mean residual norm at L_d. L_d from {9, 13, 17} and c from {0.1, 0.2, 0.3, 0.4, 0.6} are chosen on development rows: the smallest c (then the smallest L_d) for which between 20% and 80% of disrupted answers become incorrect. The choice goes in the selection manifest. If no pair qualifies on development rows, an amendment is written before any held-out row is run.

**Two reports on identical text.** Both use the B3 P(True) follow-up turn on the same token sequence:
- **R_cached:** computed by continuing from the disrupted generation, with its cached keys and values. No disruption on the follow-up tokens.
- **R_replay:** computed by a fresh pass over the same tokens with no disruption.

The outcome is whether the disrupted answer is correct.

**First-order accounts and what they predict.**
- **Re-reading:** the report judges the answer text. The text is identical in both reports, so R_cached adds nothing to R_replay.
- **Simple statistic of the states:** the report follows a heuristic such as a norm or a confidence value of the disrupted run. Then R_cached adds nothing once these statistics are given. They are: mean and minimum answer token log-probability and first-token entropy in the disrupted run; answer length; residual norm at the last answer token at the SQ1 layer and at the P3 layer; mean and maximum per-token KL divergence between the disrupted and undisrupted next-token distributions over the answer.

**Monitoring account:** the report depends on how the answer was produced, beyond both. Then R_cached adds information.

**Models.** M0 = logistic regression on the listed statistics and R_replay. M1 = M0 plus R_cached. Intervals cluster on item groups, so the four disruptions of an item stay together. SUPPORTED if Brier(M0) − Brier(M1) has a lower bound above 0.01.

**Gates.** With α = 0, |R_cached − R_replay| ≤ 0.01 on at least 95% of rows (the cache path adds no difference of its own). Both outcomes occur on held-out rows in at least 20% each.

**Reading.** SUPPORTED does not show a second-order representation: the cached states could reach the report through a first-order route not in the list. NOT SUPPORTED means the report showed no access to the generation history beyond these accounts, at this size.

## 10. Power

Planning standard deviation of a paired Brier difference: 0.15, as in PRE-MIS-006 (a judgement, not a measurement).

- **SQ1, SQ2:** about 1,200 held-out rows per dataset. A true gain of 0.02 is detected about two times in three, 0.03 reliably, and a gain near 0.01 not reliably.
- **SQ4:** only rows answered correctly qualify. With accuracy near 0.4, about 500 held-out items. Four disruptions per item are correlated, so the effective size is between 500 and 2,000. At 500, a gain of 0.03 is detected about 85 times in 100 and a gain of 0.02 about one time in three.

A NOT SUPPORTED verdict is a failure to reach the threshold at this size, not proof of absence.

## 11. Stage 0

Stage 0 runs only after the owner approves the frozen manifest. It uses rows that earlier studies used, or development rows outside the study draw, is labelled development, and is not evidence.

1. Environment: existing smoke tests; commit, model revision, weight hashes.
2. **Exclusion scan (blocking):** section 4.
3. **Licence check (blocking):** section 4.
4. Pilot: 200 used NQ-Open rows, 100 TriviaQA and 100 GSM8K rows outside the draw. Checks: capture at P1, P2, P3 and layers 8 to 24; class balance; truncation rate; forced answers; neutral prompt; shuffled labels; write-once outputs; the SQ4 no-op gate and the flip rate over the grid.
5. Label audit: 40 rows per dataset (section 5).
6. Stage 0 report: pass or fail per check, in `docs/validation/pre-mis-008-stage0-report.md`, with JSON results under `docs/validation/`.

A change to any rule after Stage 0 is a dated amendment, pushed before the held-out draw.

## 12. Freeze and run

1. This text and `PRE-MIS-008-freeze.json` are pushed. The owner approves the manifest.
2. Stage 0 code is written and Stage 0 is run.
3. A code manifest (`PRE-MIS-008-code-freeze.json`) pins the code, configuration, dataset files, model files and embedding model. It is pushed before the draw.
4. Draw, development run, selection manifest (layers, L2, L_d, c), pushed.
5. Held-out run, scored once. Every run records commit, start and end times, environment and seeds. Failed runs are kept.

## 13. Decisions of the owner (2026-12-29)

GSM8K with chain of thought. TriviaQA as the knowledge set. Forced-answer condition in scope. Layers 8 to 24 swept on development rows only.

## 14. Dependencies on earlier work (checked in the repository, 2026-12-29)

- The 72% (L1-QUESTION, 0.7238, interval 0.6565 to 0.7917) is the share of the gain over the output-side predictor that the **hidden state** at the end of the question recovers (`gen_study.share_before_answer`). It is not a text-only result.
- No question-only text baseline has been run. B1 is a new required baseline.
- The repository's `text_only` baseline is fitted on question plus answer text (`gen_predictive.py`, `final_eval.py`).
- The Line 2 neutral control and the rival-lookup finding are the reasons for C2 and for the two reports on identical text in SQ4.

## 15. What this study would not establish

- A readout or a report is not truth. A consistent wrong answer scores as certain.
- Linear readouts do not exclude nonlinear traces.
- A random disruption is artificial. SQ4 says nothing about spontaneous monitoring.
- The string rule misses correct answers phrased unlike the key.
