---
type: decision
status: taken by the executor under the owner's delegation (2026-12-11); implemented; executed
created: "2026-12-11"
updated: "2026-12-11"
tags:
  - tfm
  - decision
  - line-2
id: ADR-020
---

# ADR-020 - Line 2: objective scoring without human labels (PRE-MIS-002)

## Context
The owner stated on 2026-12-11 that BiPrism is no longer a UAX thesis (so the permission question of [[ADR-019 - Line 2 Knowledge Target Design]] no longer blocks), delegated the design and freeze, and asked that independent judge validation be kept but that a valid alternative be sought if the 40 blind human labels were needed. The judge (J1) cannot validate itself and no human labels were supplied.

## Decision
Run line 2 as PRE-MIS-002: four-option multiple choice built from NQ-Open gold answers, letter parsed by a fixed rule, key rebuilt from the dataset, so no judge or human label is involved. Instruction B chosen on development rows (B3 of four). PRE-MIS-001 (free text) frozen as a design, not run. Freeze: commit + local tag `mis-freeze-1`, nothing pushed.

## Alternatives
- Free text with the judge alone: rejected (judge as its own reference).
- External benchmark with implanted behaviours (AuditBench): needs 14B to 70B models, not feasible locally; not downloaded.
- Programmatic tasks (arithmetic): objectively checkable but not tied to a knowledge-under-instruction question for this model without new design; not pursued.

## Consequences and limits
Multiple choice with distractors from other questions is easier than recall (recognition). Result in [[EXP-021 - PRE-MIS-002 Instructed Objective]]: inconclusive. The freeze tag was deleted and recreated once, locally, before data collection, to include the second study's manifest (recorded in the tag message).
