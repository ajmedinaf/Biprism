# PRE-RAG-001: hand labels by the author on 100 answers

**Status: post hoc. It changes no label, metric or verdict.** On 2026-12-24 the author stated that they labelled 100 answers by hand and blind: the first 50 rows of the laws and the first 50 of the Debian handbook. The filled sheets are [`boe/test-sheet.csv`](../../fixtures/pre-rag-001/boe/test-sheet.csv) and [`debian-handbook/test-sheet.csv`](../../fixtures/pre-rag-001/debian-handbook/test-sheet.csv), added in commit `be7cf1b`. [`scripts/rag_human_audit.py`](../../scripts/rag_human_audit.py) computes everything below and writes [`pre-rag-001-human-audit.json`](pre-rag-001-human-audit.json).

## Agreement with the blind automatic labels

| | A: laws | B: Debian handbook | Both |
| --- | --- | --- | --- |
| Three classes | 48 of 50, kappa 0.913 | 49 of 50, kappa 0.956 | **97 of 100, kappa 0.935** |
| Rows that both call correct or incorrect | 48 of 48 | 49 of 49 | **97 of 97, kappa 1.000** |

With 97 of 97, the 95% Wilson interval for the agreement goes from 96.2% to 100%. The three differences concern only the ambiguous class: `q2671` and `q0601` are incorrect for the author and ambiguous in the automatic labels, and `q1755` is the reverse.

## Agreement with the judge model (Phi-3.5-mini)

| | A: laws | B: Debian handbook | Both |
| --- | --- | --- | --- |
| Decided rows | 38 of 48, kappa 0.407 | 42 of 49, kappa 0.634 | **80 of 97, kappa 0.528** |
| Correct answers that the judge accepts | 33 of 33 | 33 of 33 | 66 of 66 |
| Wrong answers that the judge accepts | 10 of 15 | 7 of 16 | **17 of 31 (55%)** |

All 17 errors of the judge go the same way: it accepts an answer that the author calls wrong. This supports the finding of the study that the judge is lenient. The study measured 38% on 149 wrong answers with automatic labels; this sample is smaller and was not drawn at random from them.

## What it does not show

- **It covers 100 of the 680 test and reserve answers, all from the first test set.** The rows are the first of each sheet, not a new random draw, and none comes from the reserve. The other labels, all calibration labels included, remain automatic.
- One labeller, who is also the author of the study. Nobody else witnessed the labelling. The author's statement is the evidence that it was done by hand and blind.
- **These rows had been labelled before by a second language model** ([record](pre-rag-001-result.md)). The record of that check implies its labels: they equal the automatic ones except for `q1755`, which it calls ambiguous. The author's labels therefore match that model on 98 of 100 rows, and share its one departure from the automatic labels. The files are different: the hashes and two labels do not match. High agreement is also what easy rows would give. The repository cannot tell these explanations apart, so it states the fact.
- The questions were written by a language model and no person has reviewed them.
