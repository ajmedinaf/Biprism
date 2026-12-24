<h1><img src="docs/media/biprism-header.svg" alt="Biprism: See beyond behavior." width="760"></h1>

**A model's internal state can predict that its answer is wrong. That does not mean the model uses that signal, that the probe reads what you named, or that the benefit will transfer.**
Biprism tested each of those claims separately in small open models, under preregistered rules. The study is closed, and one follow-up has been run since. It publishes what failed next to what worked, and how well the date of each rule can be proved.

[Final record](docs/research.md) · [Errata](docs/errata.md) · [Build on it](docs/building-on-biprism.md) · [Biprism Audit](docs/audit.md) · [Apache 2.0](LICENSE)

![Four findings: internal states predict errors, steering them changes little, the readout also knows the answer key, and transfer of the gain is not established.](docs/figures/fig1-hero.svg)

## Results

Gains are reductions in Brier score with 95% cluster-bootstrap intervals, unless the row says otherwise. Each verdict holds only for the models, data, layers and judges of its study.

### Main results

GitHub recorded each protocol before its result, except for the first of the two studies in the top row ([freeze audit](docs/validation/freeze-audit.md)).

| Question | Verdict | Result | Main limit |
| --- | --- | --- | --- |
| Does the state predict errors beyond the output? | **Supported** for Gemma 3 4B IT | 0.0307 (0.0278 to 0.0336); replicated at 0.0325 (0.0290 to 0.0359) | 72% of the gain exists before the answer. Two other models: partial |
| And beyond self-consistency and semantic entropy? | **Supported** | 0.0521 (0.0438 to 0.0602) | Labels from one judge model. With P(True) added after the verdict: 0.0484 (0.0399 to 0.0566) ([record](docs/validation/mis6-line1-scores.md)) |
| Does steering along the readout change accuracy? | **Bounded negative** | Six intervals between -0.0128 and 0.0219; tolerance ±0.03 | These directions, layers and doses only |
| Does a probe improve a Spanish RAG assistant? | **Inconclusive** | Coverage gain of 13.2 points (1.7 to 33.2) on laws, 2.5 points (-1.9 to 8.5) on a second corpus | Labels assigned by a language model. The author checked 100 of them by hand: 97 of 100 agree, kappa 0.935 ([audit](docs/validation/pre-rag-001-human-audit.md)) |

### Follow-up: the state against P(True)

A new study, run after the closure. Qwen3-4B answered 4,320 questions of TriviaQA, scored by a fixed rule without a judge model. GitHub recorded the protocol before the questions were drawn.

| Question | Verdict | Result | Main limit |
| --- | --- | --- | --- |
| Does the state add at least 0.01 once the baseline can ask the model whether its answer is true? | **Not supported** on Qwen3-4B | 0.0042 (0.0020 to 0.0065): above zero, below the useful size | On Gemma most of the gain remains, but that check is descriptive. This study uses another model and dataset, and it follows three failed pilots ([record](docs/validation/pre-rel-002-result.md)) |

### Secondary: a case study in what a probe measures

The model is told to choose a wrong option, and we predict whether it will. Read these with the first row: the design has a flaw that we found after the fact.

| Question | Verdict | Result | Main limit |
| --- | --- | --- | --- |
| Can the outcome be known without a probe? | **Yes** (post hoc) | Comparing the neutral and the instructed answer is right on 597 of 597 held-out answers of Qwen3-4B. The same holds by construction for Gemma | Found after the studies were run |
| Does the state predict it better than simple output features? | **Supported** for Gemma 3 4B IT | 0.1260 (0.1178 to 0.1339) | Weak baseline. The repository cannot prove that the rule came first |
| Is that gain independent of the answer key? | **Cannot be established** | A refitted probe still read the key at 0.9415 after erasure | The gate failed, so the gain is not interpreted |
| Does that gain appear in a second model? | **Not supported** on Qwen3-4B | -0.0083 (-0.0280 to 0.0107) | Stronger instruction and fewer rows than on Gemma |

### Exploratory: no rule, no verdict

| Question | Observation |
| --- | --- |
| Does the Gemma gain need the answer key? | Not a linearly readable one. LEACE takes a refitted key probe from 0.951 to 0.241 (chance level), and the gain goes from 0.1324 (0.1227 to 0.1415) to 0.1020 (0.0924 to 0.1113): 77% of the gain remains. What carries the rest is unknown. This needs its own preregistered test |
| How hard is the key to erase? | INLP leaves the probe at 0.479 on Gemma after 360 directions. On Qwen3-4B, 9 directions bring it from 0.719 to 0.260, but with 830 development rows against 3,738 development rows |
| Does the choice of labeller matter? | A small judge accepted 57 of 149 wrong answers (38%) and 516 of 517 correct answers, measured against blind automatic labels |

Nothing here certifies the safety of a model, and nothing here is about spontaneous deception or hidden goals. No outside group has reviewed or reproduced the study.

## Reproduce

These three commands need no GPU, model or dataset. They install the project, check every number of this page and of the final record against the stored results, and redraw the figures.

```shell
uv sync --locked
uv run --locked python scripts/check_numbers.py
uv run scripts/make_figures.py
```

The tests run with `uv run --locked pytest`. Refitting the studies needs model weights and laboratory files that are not in the repository: see [reproducibility](docs/reproducibility.md).

## Use it: Biprism Audit

`biprism audit` tells you which answers of a Spanish RAG assistant can be used without human review at a stated accuracy. It uses labels and black-box signals only. It has no internal probe, because the study above did not justify one ([decision](docs/adr/ADR-024%20-%20Biprism%20Audit%20Without%20Probe.md)).

```shell
uv run --locked biprism audit fit --records <records.jsonl> --out <new folder> --target 0.90
```

## How to read the evidence

![How a predictive claim is tested: the same answers are scored by a predictor that sees only outputs and by one that also reads the internal state, and the gain counts only if it clears a preset threshold while the controls add nothing.](docs/figures/fig0-protocol.svg)

- **The proof of each freeze is graded.** Most protocols reached GitHub before their results. For one study this cannot be shown. See the [freeze audit](docs/validation/freeze-audit.md); `scripts/check_freezes.py` compares the frozen files with their manifests.
- **Claims are machine-readable.** [`docs/claims.json`](docs/claims.json) gives each verdict with its limits and the stored value behind it.
- **A failed gate is a result.** It is reported as "cannot be established" and the gain is not interpreted.
- **Every label has a stated origin.** Most outcomes come from a judge model or a fixed rule. The author made the human checks, which are small, and supervised the whole study. In the RAG study a language model assigned the labels, and the author checked 100 of them by hand. See [label provenance](docs/validation/label-provenance.md).
- **AI agents did much of the work.** They wrote code, RAG questions and labels, and drafts. The records say where.

The final record is [`docs/research.md`](docs/research.md). Corrections are in [errata](docs/errata.md).

## Build on it

[Building on Biprism](docs/building-on-biprism.md) lists the reusable parts and six studies worth doing next. The [protocol template](docs/protocol-template.md) turns the errors of this project into gates for the next one.

## Repository

| Path | Content |
| --- | --- |
| [`docs/figures/`](docs/figures/) | The protocol diagram and the five result figures |
| [`scripts/`](scripts/) | Figure code and checks of numbers and frozen files |
| [`docs/preregistration/`](docs/preregistration/) | Protocols, amendments and freeze manifests |
| [`docs/validation/`](docs/validation/) | Result files, records and audits |
| [`docs/adr/`](docs/adr/) | Decision records |
| [`src/biprism/`](src/biprism/) | [Core library](docs/core.md), study modules, declarative runner (`biprism --config`) and Biprism Audit |
| [`fixtures/pre-rag-001/`](fixtures/pre-rag-001/) | RAG questions and blank label sheets. The Debian folder is CC BY-SA 3.0 |

[Contributing](CONTRIBUTING.md) · [Cite](CITATION.cff) · [Security](SECURITY.md) · [Licensing](docs/licensing.md)
