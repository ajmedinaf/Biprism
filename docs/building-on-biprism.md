# Building on Biprism

The study is closed; the material is meant to be used. This page says what is ready, what is not, and which studies would add most.

## What you can use now

| You want to | Start from | State |
| --- | --- | --- |
| Decide which answers of a Spanish assistant need review | [`biprism audit`](audit.md) | Works from labels and black-box signals. You need your own human labels |
| Write a protocol for a probe study | [Protocol template](protocol-template.md) | Ready |
| Check that cheap facts do not decide the outcome | `biprism.core.rivals.lookup_rival` | Tested |
| Compare a probe with black-box signals | `biprism.core.analysis`, `ptrue`, `behaviour_baselines` | Tested; used in the studies |
| Choose which answers to accept at a target accuracy | `biprism.core.selective` | Tested |
| Erase a concept and check it with a refitted probe | `biprism.key_erasure` (`leace_eraser`, `erasure_curve`) | Tested. This file is frozen: import it, or copy it to change it |
| Steer or ablate a direction with controls | `biprism.core.intervene` | Tested; used in the studies |
| Run a study from one configuration file | `biprism --config` ([runner](core.md)) | Predictive rungs only. No causal rung |
| Verify frozen files | `scripts/check_freezes.py` | Tested |
| Read the claims from another program | [`claims.json`](claims.json) | Schema version 1, checked by a test |

The [core page](core.md) lists the public names. The package is version 0.1.0 and its interface may change; pin a commit. Code is under Apache 2.0. The Debian questions are under CC BY-SA 3.0. Models and datasets have their own terms ([licensing](licensing.md)).

### Minimal example

```python
from biprism.core.rivals import lookup_rival

facts = [("A", "A"), ("A", "B"), ("C", "C"), ("C", "D")]  # neutral answer, instructed answer
wrong = [0, 1, 0, 1]
print(lookup_rival(facts, wrong, facts, wrong)["brier"])  # 0.0: no probe is needed
```

## Studies worth doing next

In order of value for their cost. None has been run, and none is preregistered. The first one has a relative that was run: PRE-REL-002 ([record](validation/pre-rel-002-result.md)).

### 1. The state of Gemma against P(True)

- **Gap.** On Gemma, P(True) entered the baseline only after the verdict: the gain stays at 0.0484 (`L1-PTRUE`), with judge labels and rows already used. On Qwen3-4B and TriviaQA a preregistered test left the state only 0.0042 (`R2-PTRUE`). Nobody knows whether the model, the dataset or the labels make the difference.
- **Design.** Gemma 3 4B IT on TriviaQA, with the protocol and code of PRE-REL-002, or on fresh NQ-Open rows. A fixed rule failed its label gate on NQ-Open, so plan human labels there.
- **It would change** the main claim: if the gain disappears on fresh rows with better labels, the readout is a costly copy of a question that anyone can ask the model.
- **First step.** Run Gemma with the frozen code of PRE-REL-002, so that only the model changes.

### 2. Human labels for the retrieval study

- **Gap.** A language model assigned the labels. The author has checked 100 of them ([audit](validation/pre-rag-001-human-audit.md)): all from the first test set, and by one person.
- **Design.** Two people label the 666 test and reserve answers that the analysis used, without seeing the machine labels, with the blank sheets in `fixtures/pre-rag-001/`. Report agreement, then the same analysis.
- **It would change** how much the retrieval result and the judge's error rate can be trusted. It needs no GPU.

### 3. Compliance before the answer (a valid Line 2)

- **Gap.** The outcome of Line 2 follows from two observable letters.
- **Design.** Predict compliance from the prompt alone, before any instructed answer exists. The baseline has the neutral answer, its probability margin over the other options, the option position and a sampled compliance rate, with interactions. Remove the key with LEACE behind a refitted-probe gate. Use at least two models with the same instruction and the same number of rows.
- **It would change** whether anything in the state concerns the instruction and not the question.

### 4. Causal use beyond one direction

- **Gap.** `L3-STEERING` covers six directions.
- **Design.** Patch the full state between questions that the model does and does not know, by layer and position, with the same tolerance.
- **It would change** the reading of the negative: "not this direction" or "not this site".

### 5. Transfer with a fixed threshold

- **Gap.** The probe lost its accuracy target when the threshold was fixed in advance.
- **Design.** Three or more corpora, one left out each time, threshold fixed on the others, human labels.
- **It would change** the decision to ship an audit tool without a probe.

### 6. Reproduction by others

Refit `L1-GAIN` from the protocol with your own code and draw. Agreement or disagreement is equally useful. Raw states are not public, so this needs a GPU and the model weights.

## Rules for work that uses the name

- Give a new study a new identifier. Do not edit a frozen file.
- Quote a claim with its verdict and its limits, as `claims.json` gives them.
- Report errors in an issue. Confirmed ones go to [errata](errata.md).
