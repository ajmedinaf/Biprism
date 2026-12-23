# A probe that predicts your model's errors may not be reading what you think

*Preregistered tests of internal reliability signals in small open models. Code, protocols and result files: [Biprism](https://github.com/ajmedinaf/Biprism). Paper: [PDF](https://github.com/ajmedinaf/Biprism/blob/main/paper/main.pdf).*

**Summary**

- A linear readout of Gemma 3 4B IT predicts wrong answers better than its outputs do, and better than outputs plus self-consistency and semantic entropy. Most of that signal exists before the model writes anything.
- Steering along the same directions does not change accuracy by more than our preset tolerance of ±0.03.
- A readout that predicts whether the model will follow an instruction to answer wrongly also knows which option is right. We tried to remove that knowledge in the obvious way, checked with a refitted probe, and failed the check.
- In a retrieval assistant, a probe that helped on one corpus did not meet its transfer rule on a second one. With a threshold fixed in advance, only the black-box score kept its accuracy target.
- We repeated the instructed-wrong-answer test on Qwen3-4B with a rule frozen in advance. **The gain did not replicate**: -0.0083 (-0.0280 to 0.0107).

![Four findings](figures/fig1-hero.svg)

## Why we did this

A popular plan for overseeing models is to read their internal states. The usual evidence is a probe with a high score. We wanted to know what that score buys, so we split the claim into parts that can fail separately: prediction, causal use, identity of the signal, and transfer. Each part had a protocol, a threshold and gates, frozen with hashes before the evaluation data were seen.

## 1. The state predicts errors

On fresh NQ-Open questions, adding the layer-17 state to output features gives a Brier gain of 0.0325 (0.0290 to 0.0359). An earlier study gave 0.0307 (0.0278 to 0.0336). Against stronger baselines, with self-consistency and semantic entropy from five samples, the gain is 0.0521 (0.0438 to 0.0602) in a separate study.

The less exciting part is that the state at the end of the question already gives 72% of the gain. The rest is 0.0090 (0.0066 to 0.0113). Mostly, the probe knows that the question is hard.

It is also not a general law. Phi-3.5-mini passes with one judge and not with the other, and Gemma 3 1B IT is inconclusive.

## 2. Moving the state does not move accuracy

We steered along six readout directions at three layers. Every 95% interval for the change in accuracy lies between -0.0128 and 0.0219. The steering did something: it changed 30% to 51% of the answers. It just did not make them more or less correct in a systematic way. Other directions remain untested.

## 3. The readout knew the answer key

The model answers four-option questions, and in one condition we tell it to prefer a wrong option. From the state at the last prompt token we predict whether it will comply. The gain is large: 0.1260 (0.1178 to 0.1339), with AUROC 0.635 to 0.943. It would be easy to call this a detector of objective-following.

But the same state reveals the position of the correct option with accuracy 0.864, where chance is 0.25. If a predictor sees the letter the model chose and also knows the right letter, it only has to compare them. No representation of an objective is needed.

So we preregistered a control: project out the probe's subspace, fit a **new** probe, and require it to be near chance before reading any gain. The new probe scored 0.9415. The frozen verdict is "cannot be established", and we did not get to say anything about the gain.

If you use erasure as a control, refit the probe. The original probe is at chance by construction, and it will tell you that everything went well.

## 4. A second model, and erasing until the probe fails

A result on one model is an anecdote, so we froze a second test on Qwen3-4B and ran it once. All gates passed. With 597 held-out answers the gain is -0.0083 (-0.0280 to 0.0107). Verdict: **not supported**.

![The judge errs one way, and the gain does not replicate](figures/fig4-judge-second-model.svg)

This is not a clean model-against-model comparison. We had to use a stronger instruction, because Qwen ignored the original one in a pilot. The sample is smaller, with 830 development rows against 2,919 development rows for Gemma. Output features alone also predict better on Qwen (AUROC 0.756, against 0.635). Any of these could explain part of the gap, and we cannot separate them. What we can say is that the large Gemma number is not something to expect from the next model.

We also ran the erasure to the end, as an exploratory analysis on the Qwen states:

![Erasure curve](figures/fig2-key-erasure.svg)

A refitted key probe falls from 0.719 to 0.454 after one round of INLP, and to 0.260 after three rounds (9 directions). LEACE gets 0.286 in one step. Random directions leave it at 0.717. So here a refitted linear probe does lose the key, although with few rows that is weaker than saying the key is gone.

It does not answer the question we cared about. Qwen shows no gain before erasure, so there is nothing to explain away. The Gemma states sit on a lab machine that we could not reach for this post. The code is ready, and until it runs that question is open.

## 5. The gain did not earn its place in a product

We tested the probe in question answering over Spanish laws and over the Debian administrator's handbook. On the laws, coverage at 90% accuracy rose by 13.2 points (1.7 to 33.2). On the handbook it rose by 2.5 points (-1.9 to 8.5), and our rule needed at least 6.6 points. Verdict: inconclusive.

![Risk and coverage](figures/fig3-rag-operating-points.svg)

That metric picks the best cut on the test set. With a threshold fixed on calibration data, the black-box score accepted 62.4% at 90.4% accuracy on the laws. With the probe the system accepted 84.6% at 84.2% accuracy. It accepted more and broke the promise. We shipped [Biprism Audit](https://github.com/ajmedinaf/Biprism/blob/main/docs/audit.md) without a probe.

## 6. Check who labels your data

Our small judge model accepted 516 of 517 correct answers, and also 57 of 149 wrong answers (38%). Its errors go one way. With its verdicts as labels, the gain on the laws falls to 5.8 points (-0.8 to 15.5).

"Wrong" here means wrong according to a blind but **automatic** labelling process. No person checked the retrieval labels, and the questions were machine-written too. In the other studies the human checks are small, come from one person and were not witnessed; one set was voided because its origin could not be verified. The [full list](https://github.com/ajmedinaf/Biprism/blob/main/docs/validation/label-provenance.md) says what decided each outcome.

## What would change our minds

- **On causal use:** a direction, layer or component whose intervention moves accuracy by more than ±0.03 under the same gates.
- **On the objective readout:** a gain that appears in several models and survives when a refitted probe can no longer read the key.
- **On monitors in practice:** a probe whose threshold, fixed in advance, keeps its accuracy target on a corpus that it was not tuned on, with human labels.

## Limits

Small models, short factual answers, few layers, mostly one dataset. Nothing here is about spontaneous deception or hidden goals. AI agents wrote much of the code, the retrieval questions and labels, and the first draft of this post. They also designed and ran the second-model study at the author's request.
