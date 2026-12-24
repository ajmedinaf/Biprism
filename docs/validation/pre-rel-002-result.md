# PRE-REL-002 (P(True) in the baseline, Qwen3-4B on TriviaQA): result record

Protocol: [`PRE-REL-002.md`](../preregistration/PRE-REL-002.md), frozen with [`PRE-REL-002-freeze.json`](../preregistration/PRE-REL-002-freeze.json) at commit `12a32f9`. The author chose the dataset, labelled the 120 pilot answers blind to the rule and approved the protocol. An AI agent wrote the protocol and the code, ran the study and wrote this record. No person has checked the analysis or this record.

## Verdict

**Not supported.** The layer-18 state at the end of the question lowers the Brier score by **0.0042, 95% interval 0.0020 to 0.0065**, over output features, sampling scores, P(True) and question length. The rule needed an estimate of at least 0.01. The upper bound is below 0.01.

The gain is not zero: the whole interval is above it. It is smaller than the size that the protocol calls useful. The stricter rule of Line 1, a lower bound above 0.01, would not have been met either.

## Freeze and run

| Item | Value |
| --- | --- |
| Freeze received by GitHub | 2026-12-23 17:00:35 UTC |
| Sample drawn | 17:00:40 UTC |
| Generation | 17:00:50 to 21:12:20 UTC, 9 shards, none interrupted or repeated |
| Generation time | 15,046.5 s, 4.18 h (cap 6 h) |
| Reader fix received by GitHub | 21:13:01 UTC, before any score existed |
| Analysis written | 21:21:11 UTC |
| Hardware | 4-core CPU, bfloat16, batch 24, peak memory 12.0 GB |

## Gates

| Gate | Result |
| --- | --- |
| R1 Complete | Met: 4,320 questions, 5 samples each |
| R2 Truncation | Met: 35 of 4,320 greedy answers hit the token limit, **0.81%** (limit 10%) |
| R3 Classes | Met: 1,171 incorrect and 766 correct in development, 1,017 and 728 in test |
| R4 Numbers | Met |
| Shuffled labels, mean of 20 | Clean: -0.0000 (-0.0001 to 0.0001) |
| Random features | Clean: 0.0001 (-0.0002 to 0.0003) |

The limit of gate R2 was raised from 5% to 10% by the author before the freeze. The observed share would have met either limit. No answer was an abstention or empty. The rule scored 40.8% of all answers as correct.

## Predictors on the 1,745 test rows

| Predictor | Brier | AUROC | ECE |
| --- | --- | --- | --- |
| Base rate | 0.2436 (0.2385 to 0.2486) | | 0.0217 (0.0019 to 0.0457) |
| Sampling scores | 0.1841 (0.1755 to 0.1933) | 0.772 (0.751 to 0.792) | 0.0339 (0.0197 to 0.0551) |
| State alone | 0.1791 (0.1696 to 0.1887) | 0.800 (0.779 to 0.821) | 0.0349 (0.0264 to 0.0577) |
| Output features | 0.1572 (0.1472 to 0.1681) | 0.848 (0.827 to 0.865) | 0.0289 (0.0247 to 0.0524) |
| **P(True) alone** | 0.1524 (0.1425 to 0.1626) | 0.859 (0.840 to 0.876) | 0.0802 (0.0659 to 0.0992) |
| B, all of them but the state | 0.1281 (0.1176 to 0.1384) | 0.896 (0.880 to 0.911) | 0.0311 (0.0244 to 0.0522) |
| **B+S, with the question state** | 0.1239 (0.1137 to 0.1339) | 0.902 (0.887 to 0.917) | 0.0273 (0.0220 to 0.0473) |
| B+A, with the answer state | 0.1192 (0.1090 to 0.1291) | 0.909 (0.895 to 0.923) | 0.0325 (0.0243 to 0.0508) |

P(True) is the best single signal, better than the state alone.

## Paired differences

Positive favours the second predictor. Only the first Brier value has a verdict.

| Contrast | Brier | AUROC | ECE |
| --- | --- | --- | --- |
| **B to B+S** | **0.0042 (0.0020 to 0.0065)** | 0.0058 (0.0022 to 0.0096) | 0.0038 (-0.0080 to 0.0144) |
| B to B+A | 0.0090 (0.0058 to 0.0121) | 0.0130 (0.0082 to 0.0180) | -0.0015 (-0.0129 to 0.0130) |
| B+S to B+A | 0.0047 (0.0020 to 0.0075) | 0.0072 (0.0030 to 0.0112) | -0.0053 (-0.0157 to 0.0104) |
| B to B+S, with dataset facts in both | 0.0044 (0.0022 to 0.0065) | 0.0055 (0.0020 to 0.0089) | 0.0034 (-0.0105 to 0.0137) |

**Question or answer.** The state before the answer gives 47% (24% to 72%) of the gain of the state after it. In the Gemma study the share was 72%, with another dataset, baseline and outcome. The gain after the answer also stays below 0.01 as an estimate.

**Dataset facts.** The number of aliases and the source site do not explain the gain.

## Fixed thresholds

The threshold is chosen on 638 calibration rows and applied once to the test rows.

| Target accuracy | B: coverage and accuracy | B+S: coverage and accuracy | Coverage difference | Target kept |
| --- | --- | --- | --- | --- |
| 50% | 85.7% at 48.4% | 85.9% at 48.2% | 0.2 points (-0.6 to 1.0) | Neither |
| 70% | 52.9% at 69.4% | 54.4% at 68.4% | 1.5 points (0.6 to 2.4) | Neither |
| 90% | 19.6% at 92.1% | 22.9% at 91.8% | 3.3 points (2.2 to 4.4) | Both |

At the 90% target the state adds 58 accepted answers out of 1,745, and the target is still kept. This is a small benefit, and it is descriptive. At the 50% and 70% targets both predictors miss by up to 1.8 points. P(True) alone reaches 86.2% for the 90% target and misses it.

## Exploratory: what the baseline absorbs

[`pre-rel-002-exploratory.json`](pre-rel-002-exploratory.json), from `biprism.rel2_exploratory`. It was written after the verdict, uses test rows already scored, and has no rule.

| Baseline, always with question length | Brier without the state | Gain of the state |
| --- | --- | --- |
| Output features | 0.1575 | 0.0090 (0.0054 to 0.0125) |
| Output features and sampling | 0.1575 | 0.0091 (0.0055 to 0.0126) |
| Output features and P(True) | 0.1280 | 0.0042 (0.0019 to 0.0065) |
| All, as in the protocol | 0.1281 | 0.0042 (0.0020 to 0.0065) |

P(True) removes about half of the gain. Sampling removes none of it. But without P(True) the estimate was already just under 0.01, far from the 0.0521 of Gemma on NQ-Open. So **P(True) is not the whole reason why this result is smaller than the one on Gemma.** The model, the dataset, the outcome rule and the layer also changed, and this study cannot separate them.

## What this does and does not change

- It changes no verdict of the closed study. `L1-GAIN` and `L1-SAMPLING` stand for Gemma 3 4B IT on NQ-Open.
- It answers, for one other model and dataset, the question that study left open: with P(True) in the baseline, the state adds little.
- It does not say what P(True) would do on Gemma. **Update, 2026-12-24:** a descriptive analysis has since put P(True) in the baseline of Gemma on NQ-Open, and the gain stays at 0.0484 (0.0399 to 0.0566) ([record](mis6-line1-scores.md)).

## Deviations

1. **File reader.** The frozen analysis command stopped with a decoding error while it read shard 5, before it computed anything. One sampled answer holds the control character U+0085, and the frozen reader treats it as a line break. All 4,320 records were intact. `biprism.rel2_analysis_run` splits at line feeds only, checks every shard against the hashes written at generation, and then calls the frozen analysis unchanged. The fix was pushed before the analysis ran. No frozen file was edited.

There were no others. The gain was also computed from the stored per-row predictions with separate code: the same estimate, and an interval that agrees to 0.0002.

## Limits

- **This design follows three failed pilots on another dataset.** [PRE-REL-001](../preregistration/PRE-REL-001-DRAFT.md) was closed because its rule missed the label gate twice (kappa 0.560 and 0.592) and then the model was right on only 9.2% of the questions. TriviaQA was chosen after that, and before any TriviaQA answer was generated. No main sample was drawn in PRE-REL-001.
- One 4B model, one dataset, one layer, one prompt, and answers that are Wikipedia entities.
- The fixed rule makes errors. On 119 decided pilot answers it missed 2 of 45 correct ones and accepted 1 of 74 wrong ones, against labels of one person.
- TriviaQA has been public since 2017, so the model may have seen these questions in training.
- The penalties of three single-signal baselines (P(True), sampling, output features) were chosen at the lowest value of the grid. The penalties of B and of the readout were not at an edge.
- Intervals do not include the variability of refitting.
- The study is outside the family of the [multiplicity check](multiplicity.json), which covers the closed study. A correction can only weaken a positive result, and there is none here.

## Files

The repository holds question identifiers, numeric groups, outcomes and scores. It holds no question, answer or alias text, because the licence of the dataset is not clear.

| File | SHA-256 |
| --- | --- |
| [`pre-rel-002-analysis.json`](pre-rel-002-analysis.json) | `f2ef214340c11df42e003d0493d4920111a54716978a2d0e16e59c146a359d44` |
| [`pre-rel-002-predictions.jsonl`](pre-rel-002-predictions.jsonl), calibration and test rows | `796cd3926afd847cdd2b63fa47b3e3ab25a8aaa0ad1e70c125bf0fa73a4aba61` |
| `experiments/Splits/rel2-ids.json` (laboratory) | `fa7c76c86b3286286d60b59cfbb5b9d843381d92781e3680725b9040d653ec53` |

The hashes of the nine answer and state files are in the analysis file, under `provenance`.

```shell
python -m biprism.rel2_run shard --lab-root . --index N      # N from 0 to 8
python -m biprism.rel2_analysis_run --lab-root . --out docs/validation
python -m biprism.rel2_exploratory --lab-root . --out docs/validation
```
