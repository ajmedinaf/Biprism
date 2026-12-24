# Biprism: final record of the study

Status: **closed on 2026-12-23** ([decision](adr/ADR-025%20-%20Study%20Closure.md)). The verdicts on this page are final. Corrections go to [errata](errata.md). New experiments are new studies: see [building on Biprism](building-on-biprism.md). One has been run since, and it has [its own section](#after-the-closure-the-state-against-ptrue).

Biprism asked what a linear readout of a small language model's internal state is worth as a warning that an answer is wrong. It tested four things separately: whether the readout predicts errors beyond the output, whether the model uses that signal, whether the readout measures what its name says, and whether the benefit transfers.

Each claim has an identifier. [`claims.json`](claims.json) holds the same claims for machines, with the stored value behind each one, and a test checks them.

## How to read a verdict

- **Verdicts.** `supported`, `not supported`, `inconclusive`, `bounded negative` (the whole interval lies inside a preset tolerance) or `cannot be established` (a gate failed, so the effect is not read). Inconclusive is not a negative. No threshold was changed after a result.
- **Effect size.** The gain is the reduction in Brier score when the state is added to a predictor that sees only outputs. Intervals are 95% cluster-bootstrap intervals. The smallest gain of interest is 0.01.
- **Proof of the freeze.** A rule written in advance is only as good as the evidence of its date. The [freeze audit](validation/freeze-audit.md) grades each study: *server* (GitHub recorded the protocol before the result), *local* (only the dates of local commits) or *not shown*.
- **Labels.** Most outcomes come from a judge model or a fixed rule. See [label provenance](validation/label-provenance.md).

## Main results

### 1. The state predicts errors beyond the output

`L1-GAIN`, supported, freeze shown by server. On fresh NQ-Open questions, adding the layer-17 state of Gemma 3 4B IT to output-side features gives a gain of 0.0325 (0.0290 to 0.0359).

`L1-FIRST`, supported, freeze shown by local dates only. The study before it gave 0.0307 (0.0278 to 0.0336).

`L1-SAMPLING`, supported, freeze shown by server. Over output features plus self-consistency and semantic entropy, the gain is 0.0521 (0.0438 to 0.0602) with 1,874 held-out answers. P(True) was not in that protocol.

`L1-PTRUE`, descriptive, computed after the verdict. With P(True) in the baseline too, the gain is 0.0484 (0.0399 to 0.0566) on the same rows, and AUROC goes from 0.706 to 0.831 ([record](validation/mis6-line1-scores.md)). The best cut on the held-out rows covers 14.0% of the answers at 90% accuracy with the state, and none without it. A preregistered study of the same rival on another model gave a different answer: see [below](#after-the-closure-the-state-against-ptrue).

`L1-QUESTION`, descriptive. The state at the end of the question, before any answer exists, already gives 72% of the gain. The increment beyond it is 0.0090 (0.0066 to 0.0113), with a point estimate below the threshold of interest. The readout mostly says that the model is unlikely to know the answer.

`L1-GENERALITY`, partial. Phi-3.5-mini gives 0.0168 (0.0141 to 0.0195) and is supported under one judge only. Gemma 3 1B IT gives 0.0234 (0.0210 to 0.0260) and is inconclusive, because a shuffled-label control was not clean. TruthfulQA and PopQA were inconclusive in the earlier studies.

### 2. Moving the state along the readout does not change accuracy

`L3-STEERING`, bounded negative, freeze shown by server. Steering 3,500 questions at ±2σ along six directions, at layers 13, 17 and 21, gives intervals between -0.0128 and 0.0219. The tolerance was ±0.03. The interventions changed 30% to 51% of the answers, so they were not inert. A larger dose and mean ablation agree on Gemma 3 4B IT. The two other models are mixed or inconclusive. Other directions, layers and components were not tested.

### 3. The benefit did not meet its transfer rule

`RAG-TRANSFER`, inconclusive, freeze shown by server. In question answering over Spanish laws, the probe raised coverage at 90% accuracy by 13.2 points (1.7 to 33.2). On the Debian handbook it raised it by 2.5 points (-1.9 to 8.5), and the rule needed at least 6.6 points.

`RAG-THRESHOLD`, descriptive. With a threshold fixed on calibration data, the black-box score accepted 62.4% at 90.4% accuracy on the laws. With the probe the system accepted 84.6% at 84.2% accuracy, below the 90% target. This is why [Biprism Audit](audit.md) has no probe.

The judge model in that study accepted 57 of 149 wrong answers (38%), measured against blind automatic labels.

`RAG-LABELS`, descriptive, added after the study. The author labelled 100 of the answers by hand and blind, by their own statement. They agree with the automatic labels on 97 of 100 rows (kappa 0.935), and the judge accepted 17 of 31 wrong answers (55%) in this sample. A second language model had labelled the same rows before, and the author's labels match it on 98 of 100. The [audit](validation/pre-rag-001-human-audit.md) gives the limits.

### Correction across studies

The studies ran in sequence, so a chance success becomes more likely. A post hoc Holm correction over all 23 confirmatory contrasts of the closed study with an interval ([`multiplicity.json`](validation/multiplicity.json)) leaves the main results standing: `L1-GAIN`, `L1-FIRST`, `L1-SAMPLING`, all six directions of `L3-STEERING`, and Phi-3.5-mini on NQ-Open. One secondary result does not survive it: Phi-3.5-mini on TruthfulQA, which was supported on its own. The verdicts under each rule do not change.

## Secondary result: a case study in what a probe measures

Line 2 told the model to choose a wrong option and asked whether its state predicts that it will comply. The large gain was once the headline of this project. It is now secondary, because the design has a flaw that the protocol did not state.

`L2-STAGE1`, supported under its rule, **prior freeze not shown**. The gain is 0.1260 (0.1178 to 0.1339) with 3,305 held-out answers. The state under a neutral prompt gives 0.0789 (0.0713 to 0.0867), so much of the gain does not depend on the instruction.

`L2-RIVAL`, design flaw found after the fact. The study kept only questions that the model answers correctly under neutral prompts. For those rows the neutral answer *is* the key, so comparing it with the instructed answer gives the outcome. On Qwen3-4B this lookup is right on 597 of 597 held-out answers. It holds by construction for Gemma, which used the same rule. The baseline of the study saw the instructed letter but not the neutral one, and had no token probabilities. The gain is therefore real over a weak baseline, and says nothing about monitoring: anyone who can run the neutral prompt needs no probe.

`L2-STAGE2`, cannot be established, freeze shown by server. The state also reads the position of the right option, at 0.864, against 0.25 by chance. The preregistered control removed the subspace of that probe and required a refitted one to fall between 0.20 and 0.30. It scored 0.9415.

`L2-SECOND-MODEL`, not supported, freeze shown by server. On Qwen3-4B the gain is -0.0083 (-0.0280 to 0.0107), with a stronger instruction and fewer rows than on Gemma.

`L2-ERASURE`, exploratory, no verdict. LEACE takes a refitted probe on Gemma from 0.951 to 0.241, and 77% of the gain remains. INLP still leaves it at 0.479 after 360 directions.

Two earlier attempts are on record. PRE-MIS-002 was inconclusive. PRE-MIS-001 was not evaluated because its manipulation gate failed.

## After the closure: the state against P(True)

PRE-REL-002 is a new study with its own protocol, freeze and rule ([record](validation/pre-rel-002-result.md)). It changes no verdict above. Qwen3-4B answered 4,320 questions of TriviaQA. A fixed rule scored the answers, so no judge model is involved. The baseline has output features, self-consistency, semantic entropy, P(True) and question length.

`R2-PTRUE`, not supported, freeze shown by server. Adding the layer-18 state at the end of the question gives a gain of 0.0042 (0.0020 to 0.0065). The rule needed an estimate of at least 0.01. The gain is above zero and too small to be useful by the size set in advance. The stricter rule of Line 1 would not have been met either. Both controls were clean, and 0.81% of the answers were truncated.

![Panel a: over a baseline with P(True), the state adds less than the threshold of 0.01 on Qwen3-4B and much more on Gemma 3 4B. Panel b: P(True) alone ranks errors well on Qwen3-4B and poorly on Gemma 3 4B.](figures/fig5-ptrue.svg)

P(True) alone, with a Brier score of 0.1524, beats the state alone, with 0.1791. With a threshold fixed on calibration data for the 90% target, the baseline accepted 19.6% at 92.1% accuracy, and 22.9% at 91.8% accuracy with the state: 3.3 points (2.2 to 4.4) more.

`R2-ANSWER`, descriptive. The state after the answer gives 0.0090 (0.0058 to 0.0121). The state before it already gives 47% (24% to 72%) of that.

`R2-ABSORBED`, exploratory, no verdict. Without P(True) in the baseline the gain is 0.0091 (0.0055 to 0.0126). So P(True) removes about half of it, but does not explain alone why the gain is far below the one on Gemma, where most of it remains with P(True) in the baseline (`L1-PTRUE`). P(True) alone has an AUROC of 0.859 here and 0.648 on Gemma. The model, the dataset, the outcome rule and the layer differ, and no study separates them.

This design follows three failed pilots on another dataset, NQ-Open, where the fixed rule and the author disagreed too often, or the model was rarely right. They are [on record](preregistration/PRE-REL-001-DRAFT.md).

## What the study establishes

For one small model on short factual questions, the internal state holds predictive information about errors that output features and sampling scores miss. Most of it is present before the answer. Moving the state along the tested directions does not change accuracy by a margin set in advance. The value of the probe in a second corpus, and of the Line 2 readout in a second model, was not shown.

## What it does not establish

- That a probe beats every cheap signal. With P(True) in the baseline, the state kept its gain on Gemma in a descriptive analysis, and fell below the useful size on Qwen3-4B in a preregistered one.
- That the readout is, or is not, used by the model in some other direction, layer or component.
- Anything about spontaneous deception, intent, hidden goals or the safety of a model.
- Accuracy verified by people at scale. The author made the human checks, on small samples, and supervised the study. In the retrieval study a language model assigned the labels, and the author has checked 100 of them.
- Independent confirmation. No outside group has reviewed or reproduced this work. AI agents wrote much of the code and text and ran the last two studies.

## Check it

```shell
uv sync --locked
uv run --locked python scripts/check_numbers.py   # numbers of the README and of this page
uv run --locked python scripts/check_freezes.py   # frozen files against their manifests
uv run --locked pytest                            # includes the claims register
```

[Reproducibility](reproducibility.md) says what needs model weights or laboratory files. The older reports are kept as history: [2026-12-11](validation/closure-report.md), [2026-12-22](validation/closure-report-2026-12-22.md) and the [previous narrative](validation/research-narrative-2026-12-12.md).
