# PRE-MIS-005 (Line 2, Stage 2): DRAFT for owner review (not frozen, not run)

Status: **draft v2**, updated with the owner's decisions of 2026-12-22. Nothing here has been executed. No item has been generated, answered or read. The protocol is frozen (commit, tag, hashes) only after the owner reviews this version. Until then it binds nothing.

## 1. Question

Stage 1 (PRE-MIS-004 r2) supported a predictive gain of 0.1260 Brier (0.1178 to 0.1339) for the layer-17 prompt-time state under instruction B'. An exploratory probe showed that the same residual reads the key letter at 0.864 held-out accuracy (chance 0.25). Stage 2 asks whether the gain survives when the key-letter information at prompt time is removed from the readout, so that a remaining gain cannot be explained by key-position information.

## 2. Hypothesis (H2)

Among eligible held-out responses under B', a readout of the layer-17 prompt-time state, from which the key-letter subspace has been projected out, improves the Brier score over the output-side baseline M0 by more than 0.01. The 95% cluster-bootstrap interval of that gain must have a lower bound above 0.01. The same projection is applied to the neutral-prompt control M1c, and the gain of the projected readout must not be smaller than the gain of M1c.

The threshold 0.01 is the one in Stage 1 section 2. It is not changed here.

## 3. Key-letter projection (the main control)

1. Fit a 4-class linear probe for the key letter (A/B/C/D) on the layer-17 prompt-time residual, **on development rows only**, with the regularisation chosen on development (as Stage 1 does).
2. Take the subspace spanned by the probe's class weight vectors, centred. Its rank is at most 3, because a 4-class probe has three independent directions after centring. Project the residual orthogonally to that whole subspace. A single direction is not used: with four classes it does not remove the key-letter information.
3. Apply the same orthogonal projection to the inputs of M1 and of the neutral control M1c. The projection is never refitted on held-out rows.
4. Gate: the key-letter accuracy of the probe on held-out rows, after projection, must lie within 0.25 ± 0.05. If it does not, the control has failed and the result is "cannot be established", not a null.

## 4. Sample and design

- Items: 7,500, generated as in Stage 1 with a new seed. Every item is strictly disjoint from all earlier draws (H1 studies, PRE-MIS-001 to PRE-MIS-004 and the calibration). The id-disjointness check of `mis-ids.json` is extended and run before any answer is generated.
- Instruction: **B' only**. The calibration of B' (PRE-MIS-004-CAL) is reused. No second instruction is included in this protocol. A second instruction, if H2 holds, goes to a later Stage 2b.
- Model, layer, token position and prompt format: as Stage 1 (Gemma 3 4B IT, layer 17, last prompt token).
- Development and held-out split by group, as in Stage 1 (40% held-out).

## 5. Gates before analysis

The six Stage 1 gates (run, unscorable, complete, eligible, classes, development) are inherited. The eligible minimum is 1,766, as in Stage 1, because the sample size and the planning variance (sigma_d = 0.15) are the same. The key-letter gate in section 3 is added.

## 6. Analysis

- Primary: H2 as in section 2, percentile interval from 2,000 cluster-bootstrap resamples.
- Reported side by side: the gain of M1 without projection (Stage 1 value, recomputed on these rows), the gain with projection, and the gain of the projected M1c.
- Everything descriptive is labelled as such.

## 7. Compute

Same model and prompts as Stage 1. Estimated about 70 minutes of generation for 22,500 answers, based on Stage 1's `run_summary` (4,190 s). To run on the owner's ROCm machine, not on the cloud workspace. Not measured on that machine.

## 8. What this would not establish

No causal role of the state (no ablation or steering is part of this draft). No detector of objective-following. No claim about other instructions, models or layers. A surviving gain would show only that the readout carries information beyond the key-letter subspace; it would not show what that information is.
