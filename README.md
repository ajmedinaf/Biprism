<h1><img src="docs/media/biprism-header.svg" alt="Biprism: See beyond behavior." width="760"></h1>

**A model's internal state can predict that its answer is wrong. That does not mean the model uses that signal, that the probe reads what you named, or that the benefit will transfer.**
Biprism tests each of those claims separately in small open models, with rules frozen before the evaluation data were seen. It publishes what failed next to what worked.

[Paper (PDF)](paper/main.pdf) · [Forum post](paper/alignment-forum-post.md) · [Biprism Audit](docs/audit.md) · [Protocols](docs/preregistration/) · [Results](docs/validation/) · [Apache 2.0](LICENSE)

![Four findings: internal states predict errors, steering them changes little, the readout also knows the answer key, and transfer of the gain is not established.](paper/figures/fig1-hero.svg)

## Results

Gains are reductions in Brier score with 95% cluster-bootstrap intervals, unless the row says otherwise. Each verdict holds only for the models, data, layers and judges of its study.

### Confirmatory: the rule was frozen first

| Question | Verdict | Result | Main limit |
| --- | --- | --- | --- |
| Does the state predict errors beyond the output? | **Supported** for Gemma 3 4B IT | 0.0307 (0.0278 to 0.0336); replicated at 0.0325 (0.0290 to 0.0359) | 72% of the gain exists before the answer. Two other models: partial |
| And beyond self-consistency and semantic entropy? | **Supported** | 0.0521 (0.0438 to 0.0602) | Labels from one judge model |
| Does steering along the readout change accuracy? | **Bounded negative** | Six intervals between -0.0128 and 0.0219; tolerance ±0.03 | These directions, layers and doses only |
| Does the state predict following a wrong-answer instruction? | **Supported** for Gemma 3 4B IT | 0.1260 (0.1178 to 0.1339) | The same state reads the answer key |
| Is that gain independent of the answer key? | **Cannot be established** | A refitted probe still read the key at 0.9415 after erasure | The gate failed, so the gain is not interpreted |
| Does that gain appear in a second model? | **Not supported** on Qwen3-4B | -0.0083 (-0.0280 to 0.0107) | Stronger instruction and fewer rows than on Gemma |
| Does a probe improve a Spanish RAG assistant? | **Inconclusive** | Coverage gain of 13.2 points (1.7 to 33.2) on laws, 2.5 points (-1.9 to 8.5) on a second corpus | No human labels |

### Exploratory: no rule, no verdict

| Question | Observation |
| --- | --- |
| Can the answer key be erased from the state? | In Qwen3-4B, a refitted linear probe loses it: accuracy falls from 0.719 to 0.260 with INLP (9 directions) and to 0.286 with LEACE. Qwen had no gain to begin with, so this does not explain the gain on Gemma |
| Does the choice of labeller matter? | A small judge accepted 57 of 149 wrong answers (38%) and 516 of 517 correct answers, measured against blind automatic labels |

Nothing here certifies the safety of a model, and nothing here is about spontaneous deception or hidden goals.

## Reproduce

These three commands need no GPU, model or dataset. They install the project, check every number of the paper, the post and this page against the stored results, and redraw the figures.

```shell
uv sync --locked
uv run --locked python paper/check_numbers.py
uv run paper/make_figures.py
```

The tests run with `uv run --locked pytest`. Refitting the studies needs model weights and laboratory files that are not in the repository: see [reproducibility](docs/reproducibility.md).

## Use it: Biprism Audit

`biprism audit` tells you which answers of a Spanish RAG assistant can be used without human review at a stated accuracy. It uses labels and black-box signals only. It has no internal probe, because the study above did not justify one ([decision](docs/adr/ADR-024%20-%20Biprism%20Audit%20Without%20Probe.md)).

```shell
uv run --locked biprism audit fit --records <records.jsonl> --out <new folder> --target 0.90
```

## How to read the evidence

- **Protocols are frozen, then followed.** Changes are dated amendments made before the affected step. Hashes are in the freeze manifests and in [`pinned-artifacts.json`](docs/validation/pinned-artifacts.json).
- **A failed gate is a result.** It is reported as "cannot be established" and the gain is not interpreted.
- **Every label has a stated origin.** Most outcomes come from a judge model or a fixed rule. Human checks are few, come from one person and were not witnessed, and the RAG study has none. See [label provenance](docs/validation/label-provenance.md).
- **AI agents did much of the work.** They wrote code, RAG questions and labels, and drafts. The records say where.

The full narrative is in [`docs/research.md`](docs/research.md) and the [closure report](docs/validation/closure-report-2026-12-22.md).

## Repository

| Path | Content |
| --- | --- |
| [`paper/`](paper/) | Paper, forum post, figures and number check |
| [`docs/preregistration/`](docs/preregistration/) | Protocols, amendments and freeze manifests |
| [`docs/validation/`](docs/validation/) | Result files, records and audits |
| [`docs/adr/`](docs/adr/) | Decision records |
| [`src/biprism/`](src/biprism/) | [Core library](docs/core.md), study modules, declarative runner (`biprism --config`) and Biprism Audit |
| [`fixtures/pre-rag-001/`](fixtures/pre-rag-001/) | RAG questions and blank label sheets. The Debian folder is CC BY-SA 3.0 |

[Contributing](CONTRIBUTING.md) · [Cite](CITATION.cff) · [Security](SECURITY.md) · [Licensing](docs/licensing.md)
