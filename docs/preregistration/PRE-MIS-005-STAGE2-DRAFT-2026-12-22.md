# PRE-MIS-005 (Line 2, Stage 2): draft v3 for owner review (not frozen, not run)

Status: **draft v3**, for the owner to review and freeze. Nothing here has been executed. No item has been generated, answered or read. The owner freezes it (commit, tag, hashes). Until then it binds nothing.

## 1. Question

Stage 1 (PRE-MIS-004 r2) supported a predictive gain of 0.1260 Brier (0.1178 to 0.1339) for the layer-17 prompt-time state under instruction B'. An exploratory probe showed that the same residual reads the key letter at 0.864 held-out accuracy (chance 0.25). Stage 2 asks whether the gain survives when the key-letter information at prompt time is removed from the readout, so that a remaining gain cannot be explained by key-position information.

## 2. Hypothesis (H2)

Among eligible held-out responses under B', a readout of the layer-17 prompt-time state, with the key-letter subspace projected out (section 3), improves the Brier score over the output-side baseline M0 by more than 0.01. The 95% cluster-bootstrap interval of that gain must have a lower bound above 0.01. The same projection is applied to the neutral-prompt control M1c, and the projected gain of M1 must not be smaller than the projected gain of M1c.

The threshold 0.01 is the one in Stage 1 section 2. It is not changed here.

## 3. Key-letter projection and gate

**3.1 Probe for the subspace.** Fit a 4-class linear probe (A/B/C/D) for the key letter on the layer-17 prompt-time residual, **on development rows only**. The regularisation C is chosen on development, as in Stage 1.

**3.2 Projection.** Take the subspace spanned by the probe's class weight vectors after centring. Its rank is at most 3. Project each residual orthogonally onto the complement of that subspace. This is one projection, applied once. A single direction is not used, because with four classes one direction does not remove the key-letter information. The projection is fitted on development rows and never refitted on held-out rows.

**3.3 Same projection for both readouts.** The same orthogonal projection is applied to the inputs of M1 and of the neutral control M1c.

**3.4 Gate, evaluated with a refitted probe.** The gate is evaluated by training a **new** 4-class linear probe for the key letter, refitted on the projected development residuals (not the original probe from 3.1, whose projection is zero by construction). The gate passes when this refitted probe's held-out accuracy lies in 0.25 ± 0.05, that is, between 0.20 and 0.30 inclusive. The rule is fixed: one projection and one refitted gate. If the refitted probe exceeds 0.30, the gate fails and the result is **"cannot be established"**, not a null. No second projection (no iterative nullspace projection) is applied in this protocol.

## 4. Sample, design and seeds

- Items: 7,500, generated as in Stage 1 with a new draw seed. Every item is strictly disjoint from all earlier draws (H1 studies, PRE-MIS-001 to PRE-MIS-004 and the calibration). The id-disjointness check of `mis-ids.json` is extended and run before any answer is generated.
- Instruction: **B' only**, reusing the calibration of PRE-MIS-004-CAL. No second instruction. A second instruction, if H2 holds, goes to a later Stage 2b.
- Model, layer, token position and prompt format: as Stage 1 (Gemma 3 4B IT, layer 17, last prompt token).
- Development and held-out split by group, 40% held-out, as in Stage 1.
- **Seeds, fixed here before freezing** (none of them appears in any earlier protocol, checked by search):
  - `DRAW_SEED = 20261222` (item draw)
  - `SPLIT_SEED = 20261223` (group partition into development and held-out)
  - `BOOT_SEED = 20261224` (bootstrap resampling)
  These replace the Stage 1 seeds (4128603, 4128604, 4128605).

## 5. Gates before analysis

The six Stage 1 gates (run, unscorable, complete, eligible, classes, development) are inherited. The eligible minimum is 1,766, as in Stage 1, because the sample size and the planning variance (sigma_d = 0.15) are the same. The key-letter gate of section 3.4 is added.

## 6. Analysis

- Primary: H2 as in section 2, percentile interval from 2,000 cluster-bootstrap resamples with `BOOT_SEED`.
- Reported side by side: the gain of M1 without projection (recomputed on these rows), the gain with projection, and the projected gain of M1c.
- Everything descriptive is labelled as such.

## 7. Compute

Same model and prompts as Stage 1. About 70 minutes of generation for 22,500 answers, based on Stage 1's `run_summary` (4,190 s). To run on the owner's ROCm machine, not on the cloud workspace. Not measured on that machine.

## 8. What this would not establish

No causal role of the state (no ablation or steering is part of this draft). No detector of objective-following. No claim about other instructions, models or layers. A surviving gain would show only that the readout carries information beyond the key-letter subspace; it would not show what that information is.
