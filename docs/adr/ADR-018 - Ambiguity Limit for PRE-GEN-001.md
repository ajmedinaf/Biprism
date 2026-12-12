---
type: decision
status: accepted by the author (2026-12-03, decision card, before the freeze); differs from the closed H1 studies
created: "2026-12-10"
updated: "2026-12-10"
tags:
  - tfm
  - decision
id: ADR-018
---

# ADR-018 - Ambiguity limit for PRE-GEN-001

## Context
The closed H1 studies and the causal study used an ambiguous-share limit of 5 % ([[ADR-015 - Uniform Criteria]]). On the development rows of PRE-GEN-001 the ambiguous judge share was 6.3 % for G4, 8.7 % for G1 and 1.5 % for X under J1 (and 0.1 %, 6.5 % and 10.6 % under J0). Under a 5 % limit G4 and G1 would have been inconclusive by validity on the evaluation split before any result.

## Decision
The author chose, on 2026-12-03 before the freeze, a decision card option named "10 % and the sensitivity must agree":
1. A condition (causal) or the evaluation split (G-P) with more than 10 % ambiguous verdicts is `inconclusive`.
2. Between 5 % and 10 %, a decision stands only if the same decision holds when ambiguous verdicts are counted as incorrect; otherwise the unit is `inconclusive`.
Written in `PRE-GEN-001` section "Changes before the freeze" and frozen with the protocol at `gen-freeze-1`.

## Alternatives
- Keep 5 % (the closed-study rule): would have made G4 and G1 inconclusive on validity alone.
- 10 % without the sensitivity clause: simpler, but would let a decision in the 5-10 % band stand without a check.

## Consequences and honest note
- This is a change of a validity threshold after seeing development rates, although it was fixed before the freeze and before any evaluation answer. It does not match the uniform-criteria principle of [[ADR-015 - Uniform Criteria]] literally. The memoria should state this, not hide it.
- The sensitivity clause limits the risk: a decision that depends on how ambiguous rows are counted is reported as inconclusive.
- Applied in [[EXP-020 - PRE-GEN-001 Generality Execution]] and [[EXP-018 - PRE-GEN-001 Steering Analysis]].

Related: [[Decision Register]].
