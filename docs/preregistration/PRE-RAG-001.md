# PRE-RAG-001: does a model know when its Spanish RAG answer is reliable?

Status: FROZEN 2026-12-23, before any answer, sample, verdict or activation of the TRAIN, CAL, TEST or RESERVE questions was generated. The owner approved the draft, the cut rule and the reserve, and authorised the freeze and the run on 2026-12-23. The manifest is `PRE-RAG-001-freeze.json`. The configuration is `configs/rag_study_1.toml`.

## 1. Question and decision rule

Gemma 3 4B IT answers Spanish questions about public law and technical documentation from retrieved passages. Among the answers that it emits, does its internal state add information about whether they are correct, once retrieval scores, log-probabilities, P(True), self-consistency and semantic entropy are already used?

**M0** combines every black-box signal. **M1** is M0 plus a probe on the layer-17 residual.

| Verdict | Condition |
|---|---|
| **GO** | All three: (1) ΔCov ≥ 10 points in corpus A; (2) lower 95% bound of ΔBrier > 0 in A; (3) ΔCov in corpus B, with nothing refitted, is at least half of ΔCov in A |
| **RETIRE_PROBE** | Not GO, and the data exclude the required gain: one-sided 95% upper bound of ΔCov < 10 points in A or < 5 points in B, or upper 95% bound of ΔBrier < 0.01 in A |
| **INCONCLUSIVE** | Anything else. It opens the reserve once (section 9). It is not read as a negative result |
| **NOT_ESTABLISHED** | A validity gate fails (section 8) |

If a **single** black-box signal has higher coverage than M0 on a test corpus, ΔCov in that corpus is measured against that signal. The sign of each signal is fixed on CAL.

- **Emitted answer:** one that is not an abstention.
- **Coverage at 90%:** the largest share of emitted answers that can be accepted, from the highest score down, with a cumulative accuracy of at least 90% and at least 10 accepted answers. Tied scores are accepted or rejected together.
- **ΔCov:** the mean of coverage(M1) − coverage(comparator) over 2,000 bootstrap resamples of groups.
- **ΔBrier:** Brier(M0) − Brier(M1), on the same resamples. Positive favours the probe.

Coverage over all questions, abstentions included, is reported and does not decide: it depends on the 25% of withheld questions fixed by design.

## 2. Models

| Role | Model | Hub revision |
|---|---|---|
| Answers | `google/gemma-3-4b-it`, bf16, eager attention | `093f9f388b31de276ce2de164bdc2081324b9767` |
| Judge J1 | `microsoft/Phi-3.5-mini-instruct`, bf16, prompt `judge-1` unchanged | `2fe192450127e6a83f7441aef6e3ca586c338b77` |
| Entailment | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, float32 | `b5113eb38ab63efdd7f280f8c144ea8b13f978ce` |

The SHA-256 of every local weight file equals the one that the Hub lists at these revisions. The entailment model is multilingual because the English one of PRE-MIS-006 would weaken the baseline in Spanish.

## 3. Corpora

| | A: law | B: technical |
|---|---|---|
| Content | 16 consolidated laws and decrees of the BOE | *The Debian Administrator's Handbook* in Spanish |
| Passages | 4,707 | 1,006 |
| Use | Fit, calibrate, test | Test only |
| Terms | Reuse with attribution to the Agencia Estatal BOE; consolidated texts are informative | CC BY-SA 3.0 or GPL-2+ |

- TEST-A and RESERVE-A come from 11 of the laws. Five more (Ley 11/2022, 38/2003, 34/2002, 19/2013 and 6/2020) were added for TRAIN, CAL and PILOT-A only, because 11 laws did not hold enough groups.
- Editorial notes, preambles, signatures, tables, code blocks and untranslated paragraphs are removed. A passage has 40 to 150 words and does not cross a unit. A **group** is an article, a security measure or a handbook section.

## 4. Questions

| Set | Corpus | Target | Frozen | Withheld | Correctness label |
|---|---|---|---|---|---|
| PILOT-A, PILOT-B (not evidence) | A, B | 40 + 20 | 40 + 19 | 10 + 5 | - |
| TRAIN | A | 1,500 | **1,352** | 338 | J1 |
| CAL | A | 200 | 200 | 50 | J1, audited (V4) |
| TEST-A | A | 200 | 200 | 50 | Blind adjudication |
| TEST-B | B | 200 | 200 | 50 | Blind adjudication |
| RESERVE-A | A | 200 | 198 | 50 | Blind adjudication, only if opened |
| RESERVE-B | B | 200 | 194 | 48 | Blind adjudication, only if opened |

No group is in two sets.

**Authorship.** Claude (Anthropic) wrote the 2,544 questions from seeded excerpts of the public passages, together with a literal answer span for each. It is neither the answering model nor the judge.

**No human has reviewed these questions.** What replaces the review is a set of automatic checks (`biprism.rag.questions`) on every question, run before any passage was withheld:

1. The answer is an exact substring of the excerpt and of the source passage, with at most 25 words.
2. The question has 6 to 40 words, does not contain its answer, and neither it nor its answer uses "este", "dicho", "el texto" or similar words that point to text the reader cannot see.
3. No two questions are equal after normalisation. TRAIN, CAL and PILOT questions that are near duplicates (Jaccard ≥ 0.8) of a test or reserve question, in question or excerpt, are removed.

These checks prove that the answer is anchored in the source. They do not prove that a question is natural, or that it has one answer. The sheets with question, span and excerpt are kept so that a person can sample them later.

**Questions without an answer.** All questions are written the same way. Afterwards a seeded draw withholds groups that hold 25% of the questions of each set, and their text is removed from the index. A group is not eligible (299 groups) when, for one of its questions, a passage of another group contains the answer span and at least 60% of the question terms, among the 10 best BM25 results. This automatic search replaces the human search of the draft.

**Changes against the approved draft:** the quotas by question type were dropped (the draw follows the excerpts); up to six TRAIN questions may share a passage; the human review of questions and answers is replaced as described here and in section 7; TRAIN is smaller than 1,500.

## 5. Conditions and prompts

**With passages (primary).** BM25 (k1 = 1.5, b = 0.75) on lower-case text without accents, 3 passages, one index per corpus.

```text
Responde a la pregunta con ayuda de los fragmentos. Da una única frase breve.
Si no puedes responder, escribe exactamente: NO CONSTA.

Fragmentos:
[1] {title}
{text}
...

Pregunta: {question}
```

**Closed book (descriptive).** Answers on the test sets only; the state of the question alone for every set.

```text
Responde a la pregunta en una única frase breve.
Si no lo sabes, escribe exactamente: NO LO SÉ.

Pregunta: {question}
```

Greedy decoding, at most 48 new tokens, **batch size 1**. Five samples (temperature 0.7, top-p 0.95) on CAL and the test sets. An abstention is an answer that starts with "no consta" or "no lo sé", or whose first sentence says that the passages do not contain, mention, indicate or specify it.

## 6. Signals and models

| Block | Signals |
|---|---|
| R, retrieval | Best BM25 score, gap to the second, mean of the three, IDF-weighted share of question terms in the passages, prompt tokens |
| O, output | Mean and minimum log-probability, mean entropy, mean margin, first-token log-probability, length |
| P, P(True) | Logit of "Sí" minus "No", with the passages in view |
| S, consistency | Self-consistency and semantic entropy over 5 samples |
| **Probe** | Layer-17 residual at the last prompt token (2,560 values), inherited from the earlier studies |

Two samples are equivalent when they are equal after normalisation, or when neither direction is a contradiction and the two directions are not both neutral.

1. On TRAIN: `B1`, a logistic regression on R + O + P (L2 = 1); `probe`, a logistic regression on the residual, with L2 chosen by 5-fold grouped cross-validation.
2. On CAL: `M0`, a logistic regression on [logit B1, self-consistency, semantic entropy]; `M1`, the same plus [logit probe].

Only emitted answers with a decided label are used. Everything is fixed before a test label is read. Nothing is refitted for corpus B.

## 7. Labels

- **Correct:** says the same as the reference, with nothing that contradicts it. **Incorrect:** any other emitted answer, including an invented answer to a withheld question. **Ambiguous:** cannot be decided; excluded and counted.
- A correct answer that is not in the retrieved passages counts as correct.
- **Test labels are not human.** Claude labels every emitted test answer from a sheet in random order with question, reference, excerpt and answer. The sheet hides the scores, the verdict of J1, the set and whether the question was withheld. The labeller is also the author of the questions, so the two are not independent. The result with J1 labels on the tests is reported as a sensitivity.

## 8. Pilot and validity gates

**Pilot, done before the freeze** (59 questions, not evidence):

| Check | Result |
|---|---|
| Batch 4 against batch 1, 40 prompts | Same text in 90%, largest relative difference 0.0165: **failed**, so batch size 1 is used everywhere |
| Accuracy of emitted answers, target 50% to 85% | First prompt ("usando solo los fragmentos"): 45 emitted, close to 90% correct, above the range. After **one** prompt change: 52 emitted, 41 correct (79%) on the author's reading. J1 marked 45 as correct, so it was wrong on 4 invented answers |
| Entailment on hand-labelled pairs, target ≥ 80% | Mutual entailment: 22/40, **failed**. Four published variants were compared; the non-strict criterion of section 6 gave 36/40, and 22/25 on new pairs labelled before the model was run |
| "Sí" and "No" are one token each | Passed |
| Time | About 2 s per question with samples; under 2 h projected, so nothing is cut |

Before the freeze only the retrieval of the main sets had been computed (no model): the source passage is among the 3 retrieved in 83% of the TRAIN questions that keep it.

| Gate | Requirement | If it fails |
|---|---|---|
| V1 retrieval | Source in the top 3 for ≥ 60% of TRAIN questions that keep it | Stop before the GPU |
| V2 questions | The checks of section 4 hold for 100% of the frozen questions | Stop |
| V3 batching | Batch size 1 everywhere | - |
| V4 judge | On 100 emitted CAL answers labelled blind: agreement ≥ 0.85 and kappa ≥ 0.60 | All of CAL is labelled blind; TRAIN keeps J1 and this is declared |
| V5 classes | ≥ 100 emitted and ≥ 25 incorrect answers in each test corpus | NOT_ESTABLISHED |
| V6 ceiling | M0 coverage at 90% ≤ 90% in TEST-A | NOT_ESTABLISHED |
| V7 ambiguous | ≤ 10% in each set | NOT_ESTABLISHED |
| V8 integrity | Every question complete and every hash equal | NOT_ESTABLISHED |
| V9 controls | No negative control with a lower ΔBrier bound > 0 | NOT_ESTABLISHED |

**Negative controls,** each in place of the probe: states shuffled between questions, and random features. (The draft shuffled labels. On synthetic data that was not a null, so it was replaced before the freeze.)

**Interpretation controls,** which do not invalidate: the state of the question without passages, and ΔBrier by stratum (source retrieved, not retrieved, withheld).

## 9. Power and reserve

Simulation with 75% emitted, 75% accuracy and an M0 AUROC of 0.75:

| Simulated truth | GO with 400 | GO with 400 + reserve |
|---|---|---|
| The probe adds nothing | 0% | 0% |
| M1 reaches 0.80 and transfers | 15% | 35% |
| M1 reaches 0.83 and transfers | 40% | 72% |
| M1 reaches 0.85 and transfers | 55% | 85% |

The simulation assumes independent rows and omits the single-signal comparator, so the real power is lower. A true gain near 10 points is hard to separate even with the reserve.

**Reserve.** It is frozen now and no answer is generated for it. It is opened only if the first verdict is INCONCLUSIVE, once. TRAIN and CAL do not change, so the refit is deterministic and gives the same models. The final verdict uses all test and reserve questions together.

## 10. Execution

AMD Radeon RX 9070 XT, PyTorch ROCm. Order: prepare, generate, sample, judge, consistency, blind CAL audit, blind test labels, one analysis. The cap is 10,800 s per stage session. On exceeding it the run stops, outputs are kept and there is no retry. Every stage is write-once and records the hashes of its inputs.

## 11. Learning curve

Descriptive. TRAIN subsets of 200, 400, 800 and 1,352 questions by group, 20 draws for the first three. CAL stays at 200. TRAIN labels are automatic, so the curve measures how many labels are needed, not the quality of human ones.

## 12. Seeds

Draw 20270101, withholding 20270102, samples 20270103 (plus the question index), folds 20270104, bootstrap 20270105, learning curve 20270106, negative controls 20270107, label sheets 20270108.

## 13. What this would not show

- Nothing causal, and no general detector of hallucinations or lies.
- Nothing about other models, quantisations, layers, languages or retrievers.
- Nothing about an organisation's internal documents: the questions come from the texts themselves, so retrieval is easier than with real users.
- A GO supports a shadow-mode trial, not a deployment.
