# PRE-MIS-006: descriptive scores and P(True) on Gemma

**Status: descriptive, computed after the verdicts. It changes no verdict and has no rule.** The author ran `biprism.mis6_scores` on their own machine (AMD Radeon RX 9070 XT) and added [`mis6-line1-scores.json`](mis6-line1-scores.json) on 2026-12-24 (commit `be7cf1b`). The protocol asked for Brier, AUROC and ECE, and they were missing until now. P(True) was not in the protocol.

Model Gemma 3 4B IT, layer 17 at the last prompt token, NQ-Open, 1,874 held-out rows, labels of the judge Phi-3.5-mini.

## What it shows

| Contrast | Brier gain of the state | Status |
| --- | --- | --- |
| Over output features (H1a) | 0.0516 (0.0430 to 0.0597) | Frozen verdict: supported |
| Over output features, self-consistency and semantic entropy (H1b) | 0.0521 (0.0438 to 0.0602) | Frozen verdict: supported |
| **Over all of these and P(True)** | **0.0484 (0.0399 to 0.0566)** | Descriptive |

P(True) takes away little of the gain on Gemma.

| Predictor | Brier | AUROC | ECE | Coverage at 90% accuracy |
| --- | --- | --- | --- | --- |
| P(True) alone | 0.2311 | 0.648 | 0.0741 | 0.6% |
| Sampling scores | 0.2286 | 0.630 | 0.0175 | 0.0% |
| Output features | 0.2185 | 0.678 | 0.0231 | 0.0% |
| Output features and sampling | 0.2186 | 0.680 | 0.0297 | 0.0% |
| All, with P(True) | 0.2120 | 0.706 | 0.0373 | 0.0% |
| Output features and state | 0.1670 | 0.824 | 0.0253 | 13.4% |
| Output features, sampling and state | 0.1665 | 0.825 | 0.0328 | 12.9% |
| **All, with P(True) and state** | 0.1636 | 0.831 | 0.0335 | 14.0% |

The state improves ranking and Brier score. It does not improve calibration: ECE stays between 0.02 and 0.04 in the combined models. Coverage uses the best cut on the held-out rows, not a threshold fixed in advance, so it is optimistic.

## Checks

- The command stops unless it reproduces the two frozen gains to 1e-6. The values in the file equal those of [`mis6-line1-analysis.json`](mis6-line1-analysis.json), and a test checks it.
- The answers, states and P(True) scores are in the laboratory. They were not checked from this repository.

## Limits

- The analysis was written after the verdicts and uses rows that had been scored before. It is evidence, not a confirmation. A preregistered test on fresh questions has not been run.
- The labels come from a judge model that accepts many wrong answers. How this affects each signal is unknown.
- The comparison with Qwen3-4B on TriviaQA ([PRE-REL-002](pre-rel-002-result.md)) mixes model, dataset, outcome rule and layer. There P(True) alone reached an AUROC of 0.859, and here 0.648. Which of the differences causes this is not known.
