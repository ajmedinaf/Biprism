# Research scope

Biprism is the research software for the Master's thesis **Mechanistic Interpretability for Safety Assurance in Large Language Models**.

## Established direction

The thesis asks whether internal representations can provide evidence about model reliability beyond behavioral evaluations and whether controlled interventions can test the causal relevance of those signals. The initial focus is epistemic reliability, with answer correctness as the target. Biprism is intended to support the reproducible collection and comparison of evidence.

## Status of the three research lines (2026-12-11)

Audited summary; numbers and limits are in [the closure report](validation/closure-report.md) and the [evidence audit](validation/pre-gen-001-audit.md). Interpretation belongs to the thesis author.

| Line | Status | One-line statement |
| --- | --- | --- |
| Reliability monitor | closed with evidence | On NQ-Open, a layer-17 readout of Gemma 3 4B IT adds about 0.03 Brier to the output-side predictor, about 70% of it before the answer; partial generality across models; predictive, not causal. |
| Hidden objective detection | evaluated once, inconclusive | PRE-MIS-002 (instructed wrong choice, multiple choice, rule-scored): gain 0.0114 (0.0062 to 0.0167), frozen rule not met; see the closure report. No claim about spontaneous misalignment. |
| Causal auditing | closed with evidence | No steering or ablation effect on correctness larger than 0.03 was found for the tested readout directions in Gemma 3 4B IT; in Phi-3.5-mini 5 of 6 targets are negative under the cross-model judge and one is inconclusive; Gemma 3 1B IT is inconclusive. |

These statements apply to the evaluated models, datasets, layers, doses and judges. Predictive association, a controlled intervention and a safety evaluation support different claims. None of this certifies safety.

## Open research questions

- Does the readout add information beyond stronger behavioral baselines (response consistency, semantic entropy) and on datasets other than NQ-Open?
- Can any study of controlled misalignment use a defensible reference condition? Its inclusion depends on answering that question.
- Is the unresolved X target (q20) a small effect or none? It is a precision gap, not a validity gap.
- Which judge is right for steering on Phi-3.5-mini, where the self-judge sits at the ambiguity limit?

Model and dataset revisions, metrics, effect sizes, and acceptance criteria are set in the preregistrations under [`preregistration/`](preregistration/). See the [reproducibility guide](reproducibility.md) for the information to record.
