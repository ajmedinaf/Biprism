# Research scope

Biprism is the research software for the Master's thesis **Mechanistic Interpretability for Safety Assurance in Large Language Models**.

## Established direction

The thesis asks whether internal representations can provide evidence about model reliability beyond behavioral evaluations and whether controlled interventions can test the causal relevance of those signals. The initial focus is epistemic reliability, with answer correctness as a candidate target. Biprism is intended to support the reproducible collection and comparison of evidence.

The software currently provides a package and development tooling. It has no implemented research methods or scientific results. Evidence from predictive association, a controlled intervention, and a safety evaluation supports different claims.

## Open research questions

- How should correctness, confidence, and uncertainty be defined and measured for the tasks under study?
- Which internal measurements add predictive value on held-out examples beyond a matched behavioral baseline?
- Which model, datasets, representations, and interventions provide a feasible and informative pilot? Which controls can distinguish a targeted causal effect from general performance degradation?
- Can any study of controlled misalignment use a defensible reference condition? Its inclusion depends on answering that question.

Model and dataset revisions, metrics, effect sizes, and acceptance criteria will be set in the experiment protocol. Conclusions should reflect the evaluated settings and their limits. See the [reproducibility guide](reproducibility.md) for the information to record.
