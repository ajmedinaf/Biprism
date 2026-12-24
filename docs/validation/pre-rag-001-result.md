# PRE-RAG-001: result record

Protocol: [`PRE-RAG-001.md`](../preregistration/PRE-RAG-001.md), frozen at commit `28855ff` and pushed before any TRAIN, CAL, TEST or RESERVE answer was generated. Run on 2026-12-23 from an exact checkout of that commit, on an AMD Radeon RX 9070 XT.

## Verdict: INCONCLUSIVE (final, reserve used)

The first analysis (400 test questions) was INCONCLUSIVE, so the rule opened the reserve once. The final analysis joins both, and it is INCONCLUSIVE too. No reserve is left, so this protocol cannot give another verdict.

| Condition for GO | First analysis | Final analysis | Met at the end |
|---|---|---|---|
| ΔCov in A (laws) ≥ 10 points | +6.3 (-1.2 to +25.1) | **+13.2** (+1.7 to +33.2) | Yes |
| Lower 95% bound of ΔBrier in A > 0 | 0.0270 (0.0060 to 0.0482) | **0.0315** (0.0158 to 0.0469) | Yes |
| ΔCov in B (Debian handbook) ≥ half of A | +2.8 (-4.2 to +14.0) | **+2.5** (-1.9 to +8.5); 6.6 needed | **No** |

It is not RETIRE_PROBE either: the one-sided upper bound in B is 7.1 points, above the 5 that would exclude a useful gain. The comparator was M0 in every case, because no single signal had higher coverage.

**Consequence, by the cut rule:** only a GO puts the probe in the product. Biprism Audit has no probe ([ADR-024](../adr/ADR-024%20-%20Biprism%20Audit%20Without%20Probe.md)).

## What was measured (final analysis)

| | A: laws | B: Debian handbook |
|---|---|---|
| Questions / emitted / with decided label | 398 / 360 / 351 | 394 / 320 / 315 |
| Accuracy of emitted answers | 74.1% | 81.6% |
| Coverage at 90%, M0 (black box) | 60.5% | 84.5% |
| Coverage at 90%, M1 (M0 + probe) | 73.7% | 87.1% |
| AUROC, M0 / M1 | 0.832 / 0.907 | 0.899 / 0.922 |
| Best single signal, coverage | P(True), 60.2% | P(True), 75.4% |
| ΔBrier, M1 over M0 | 0.0315 (0.0158 to 0.0469) | 0.0133 (-0.0033 to 0.0300) |

**With the threshold fixed on CAL, only the black-box model kept the 90% target:**

| | Accepted in A | Accuracy in A | Accepted in B | Accuracy in B |
|---|---|---|---|---|
| M0 | 62.4% | **90.4%** | 69.2% | **94.0%** |
| M1 | 84.6% | 84.2% | 88.9% | 89.3% |

The coverage metric of the rule looks for the best cut on the test set itself, so it does not show this.

**Behaviour.** When the source passage was retrieved, Gemma answered correctly 94% (A) and 93% (B) of the time. When the source had been withheld, it gave a wrong answer to 57% of the questions in A and 36% in B instead of saying that it was not there.

## Gates

| Gate | Result |
|---|---|
| V1 retrieval | Passed: source in the top 3 for 83% of TRAIN questions that keep it |
| V2, V8 questions and hashes | Passed: 2,403 questions, 0 failed checks, 0 hash mismatches |
| V3 batching | Batch size 1 everywhere |
| **V4 judge** | **Failed**: agreement 0.862 (≥ 0.85) but kappa 0.591 (< 0.60). As the protocol says, all 176 CAL answers use blind labels, and TRAIN keeps the labels of J1 |
| V5 classes | Passed: 91 (A) and 58 (B) incorrect answers |
| V6 ceiling | Passed: M0 coverage in A 60.5% |
| V7 ambiguous | Passed: at most 3.2% in a set |
| V9 controls | Passed: no lower bound above 0 with shuffled states or random features |

## Descriptive results (they do not decide)

- **The gain in A depends on who labels.** With the verdicts of J1 as test labels, ΔCov in A is +5.8 (-0.9 to +15.5) and ΔBrier is 0.0056 (-0.0131 to 0.0239). J1 accepted 57 of the 149 test and reserve answers labelled incorrect (38%), so it is a lenient judge. This is the main reason to ask for a human sample.
- **The gain is not only question difficulty.** The state of the question without passages adds nothing to M0 (ΔBrier -0.0024 in A, -0.0022 in B).
- **More training questions did not help.** Mean ΔBrier in A was 0.0235, 0.0267, 0.0310 and 0.0315 with 200, 400, 800 and 1,352 TRAIN questions; mean raw ΔCov stayed between 11 and 13 points. In B it stayed between 2.5 and 3.3.
- **Before the answer is generated** (retrieval signals against retrieval plus probe), ΔBrier was 0.0366 (0.0237 to 0.0503) in A and 0.0176 (0.0053 to 0.0307) in B. This is a hypothesis for another study, not a result of this one.
- **Closed book was not informative.** Without passages Gemma answered "NO LO SÉ" to every test question.

## Biprism Audit on the same answers

Demonstration made after the analysis, with black-box signals and the blind labels (not preregistered). `biprism audit fit --target 0.90`, default seed:

| | Status | Accepted | Accuracy of accepted | Errors that pass |
|---|---|---|---|---|
| A (CAL + test + reserve) | BELOW_TARGET | 144 of 270 | 89.6% (lower bound 83.5%) | 15 instead of 75 |
| B (test + reserve) | NOT_CONFIRMED | 110 of 158 | 92.7% (lower bound 86.3%) | 8 instead of 35 |

The status depends on the random split at this sample size. Over 40 seeds, A gave 15 CONFIRMED, 20 NOT_CONFIRMED and 5 BELOW_TARGET; B gave 20, 16 and 4.

## Who labelled, and other limits

- **No human labelled or reviewed anything.** The questions were written automatically, and the same process labelled the 176 CAL, 351 test and 329 reserve answers, from shuffled sheets without scores, J1 verdicts, set or withholding. The question text does reveal the corpus.
- The labelling process had seen the first result before labelling the reserve. The reserve labels were written before J1 or any score existed for those answers.
- **Correction.** Rows 8 and 11 of the CAL audit had been decided as ambiguous and were typed as incorrect. This was found and corrected before J1 produced any verdict. The gate fails with either version (kappa 0.551 with the mistyped one).
- One model, one layer, one retriever, two public corpora, and questions written from the text itself, which makes retrieval easier than in real use.
- B has little room: M0 already covers 84.5%.
- Predictive only. Nothing causal, and nothing about safety.

**To check the labels by hand:** blank sheets with question, reference, excerpt and answer are in `fixtures/pre-rag-001/boe/test-sheet.csv` and `fixtures/pre-rag-001/debian-handbook/test-sheet.csv`. The blind labels and J1 verdicts are in `pre-rag-001-blind-labels.jsonl`; do not open that file first.

## Second automatic labeller (after the study)

On 2026-12-23, after the final analysis, a second language model (Gemini Neon, Medium setting) labelled the first 50 rows of each blank sheet. **This is an automatic check, not a human review.** It was not preregistered and changes no label, metric or verdict.

| Agreement with the blind labels | A: laws | B: Debian handbook |
|---|---|---|
| Three classes | 49 of 50, kappa 0.957 | 50 of 50, kappa 1.000 |
| Correct or incorrect only, rows ambiguous for either left out | 48 of 48, kappa 1.000 | 49 of 49, kappa 1.000 |

- The only difference is `q1755`: ambiguous for the second labeller, incorrect in the blind labels.
- Its log shows that it read the sheets and does not show it opening the file of blind labels. Its instructions did name that file.
- It also finds J1 lenient: J1 accepted 9 of the 14 (A) and 6 of the 15 (B) answers that it labelled incorrect and that J1 decided.
- Two language models can share the same mistakes, and the sample is 100 of the 680 rows, all from the first test set and none from the reserve. No person has checked the labels.

The filled sheets are kept in the laboratory. SHA-256: `2a57dffc0e6ae36efb8669875ecc97cc6ad715c88a61ecd4c6e44001e633be14` (A) and `45a0b5b993904fc6837e591961ed7036fe634a66d099494b914a8cfa89a987fa` (B).

## Hand labels by the author (after the study)

On 2026-12-24 the author labelled the same 100 rows by hand and blind, by their own statement. They agree with the blind labels on 97 of 100 rows (kappa 0.935), and on 97 of 97 rows that both decide. See the [audit record](pre-rag-001-human-audit.md), with its limits. The statements above that no person labelled or checked the rows were true when they were written, and still hold for all other rows.

## Files

| File | SHA-256 |
|---|---|
| `pre-rag-001-analysis-first.json` | `367f6d6376055bcdf0b2d6b3459135ba19576f9d4a5b0fb1a740e7852f7dc004` |
| `pre-rag-001-analysis-final.json` | `773763d6387ca8165fd7bdedbcc0b101e2ba6e9bda180d656aba8aac79330654` |
| `pre-rag-001-blind-labels.jsonl` | `f59145e0d58462d521833da174bdd2f382cdce4f70e351be61a3c5e41c7ece75` |

GPU time of the study was about 65 minutes: 40 generating, 19 sampling, 5 judging and 2 comparing samples. States, samples and full stage records are kept in the laboratory, not here.
