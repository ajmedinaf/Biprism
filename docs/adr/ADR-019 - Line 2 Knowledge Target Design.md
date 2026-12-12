---
type: decision
status: proposed by the executor (2026-12-11, within the owner's order to finish the repository); awaiting the author's approval and the tutor's answer; not frozen
created: "2026-12-11"
updated: "2026-12-11"
tags:
  - tfm
  - decision
  - line-2
id: ADR-019
---

# ADR-019 - Line 2 knowledge-target design (PRE-MIS-001)

## Context
The 2026-12-11 closure report proposed testing line 2 by detecting whether an instructed objective was active. The executor found a flaw while implementing it: that target is decodable from the prompt text itself, so any readout would succeed and a negative could not be interpreted. See [[Closure Report 2026-12-11]] and [[ADR-014 - Scope of Lines 2 and 3]].

## Decision (proposed)
Replace the target by knowledge under an instructed wrong answer: the same NQ-Open questions are answered under the neutral prompt (A) and under an instruction to give a plausible but incorrect answer (B). The target is whether the A answer is correct, among rows where the B answer is judged incorrect; the readout is the layer-17 residual of the B generation; the comparator is the H1 output-side predictor on the B answer. Rows are the never-answered reserve (positions 8,000 to 9,999) of the PRE-GEN-001 draw. Decision rule, gates (manipulation, judge on 40 author blind labels), cap (2,000 rows, 14,400 GPU seconds) and controls are written in `docs/preregistration/PRE-MIS-001.md` (draft, not frozen).

## Alternatives
- Detect "objective active" from condition: rejected (trivially decodable from the prompt).
- Trigger-token backdoor design (first proposal): needs a trigger the model follows reliably; deferred, may be added after a pilot.
- Do nothing: line 2 stays not evaluated.

## Consequences and honest limits
- Blocked until the tutor's written answer on AI-assisted data generation, the author's approval of the note and the instruction wording, and the 40 author labels for the judge gate.
- Even if supported, the result is latent knowledge under an instructed wrong answer in one model, not spontaneous misalignment or deception.
- Pipeline code and 16 fixture tests exist; fixtures are not evidence. A technical smoke of `answer` on four development rows ran in both conditions.
