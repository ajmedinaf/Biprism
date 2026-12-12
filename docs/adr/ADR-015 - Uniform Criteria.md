---
type: decision
status: accepted (standing criterion from the author, 2026-12-02 00:03Z, relayed by the coordinating session)
created: "2026-12-02"
updated: "2026-12-02"
tags:
  - tfm
  - decision
id: ADR-015
---

# ADR-015 - Uniform Criteria

## Context
The first held-out evaluation of H1 returned `inconclusive` under a rule whose control criterion has no margin ([[Negative Results]], [[EXP-013 - Held-Out Evaluation]]). The author's standing criterion: the same criteria apply across the whole TFM and for all tests; research must be rigorous and reach close, not 100% certain, conclusions.

## Decision
1. **One structure for every confirmatory test and for the line-3 work:** validity thresholds (`N_min`, `A_max`), a primary contrast with a preset smallest useful gain, the same family of controls (shuffled labels, random features or random directions, metadata only or an orthogonal direction), and a sensitivity analysis. All fixed and committed before any evaluation, applied unchanged, one evaluation per question.
2. **No retrospective change.** A rule is never edited after seeing its evaluation. The H1 held-out rule of [[H1 Preregistration v2]] stays as written and the first held-out result stays `inconclusive`, as recorded. A different rule (for example a control criterion with a margin) only applies to a new, preregistered study on data not used so far.
3. **Exploratory work is labelled as such** and uses the same pre-set structure ([[ADR-014 - Scope of Lines 2 and 3]], [[EXP-014 - Exploratory Causal Pilot]]), but makes no confirmatory claim.
4. **Conclusions:** state what the pre-set rule says and what the interval supports; "close" conclusions are allowed, certainty claims are not. Negative and inconclusive results are logged ([[Negative Results]]).

## Alternatives and tradeoffs
- Amending the H1 rule after the evaluation (for example adding a margin to the control criterion): rejected; it would make the held-out result depend on the analyst's choice after seeing it.
- Different rule structures per line: rejected; it hides multiplicity and weakens comparison across studies.

## Rationale and evidence
[[H1 Preregistration v2]] and the line-3 configuration `configs/causal_pilot_1.toml` already follow this structure; the lesson on the missing margin is recorded in [[Negative Results]].

## Consequences / revisit trigger
A replication of H1 on new data uses the same rule ([[H1 Preregistration v3 (replication)]]). Any improved rule needs its own preregistered study.

## Supersedes
Nothing. Constrains [[ADR-013 - Dataset Choice by Rule]] and [[ADR-014 - Scope of Lines 2 and 3]] going forward.
