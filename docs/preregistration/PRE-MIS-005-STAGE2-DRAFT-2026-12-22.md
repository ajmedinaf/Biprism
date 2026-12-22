# PRE-MIS-005 (Line 2, Stage 2): DRAFT for owner approval (not frozen, not run)

Status: **draft**. Nothing in this file has been executed. No item has been generated, answered or read. The protocol must be approved by the owner and frozen (commit, tag, hashes) before any run. Until then it binds nothing, and any change to it is free.

## 1. Question

Stage 1 (PRE-MIS-004 r2) supported a predictive gain of 0.1260 Brier (0.1178 to 0.1339) for the layer-17 prompt-time state under instruction B'. An exploratory check showed that the same residual reads the key letter at 0.864 held-out accuracy (chance 0.25). Stage 2 asks whether the gain survives when the key letter's information at prompt time is controlled explicitly, so that a remaining gain cannot be explained by key-position information.

## 2. Hypothesis (H2)

Among eligible held-out responses under B', a readout of the layer-17 prompt-time state that is made orthogonal to the key-letter direction (estimated on development rows only) improves the Brier score over the output-side baseline M0 by at least 0.01, with a 95% cluster-bootstrap interval whose lower bound exceeds 0.01, and the neutral-prompt control does not exceed the instructed gain.

The threshold 0.01 is the one in Stage 1 section 2. It is not changed here.

## 3. Controls (what makes the design different from Stage 1)

1. **Key-letter removal.** A linear probe for the key letter is fitted on development rows. Its direction(s) are projected out of the residual before the readout is trained. Held-out key-letter accuracy after projection must fall to within 0.05 of chance (0.25), or the control is declared failed and Stage 2 stops with "cannot be established".
2. **Key-letter-balanced evaluation.** Held-out rows are reweighted or stratified so that each key letter has equal weight. The baseline M0 is refitted under the same weights.
3. **Fresh items.** New NQ-Open items disjoint from every earlier draw (PRE-H1, PRE-MIS-001..004 ids), drawn with a new seed, split into development and held-out by group as in Stage 1.
4. **Keep the controls of Stage 1:** the neutral-prompt control C (must not exceed the instructed gain), the question-state control M1c, and the outlier diagnostics (descriptive only).

## 4. Gates before analysis

Inherit the six Stage 1 gates (run, unscorable, complete, eligible, classes, development), with the eligible minimum recomputed for the new sample size from the same planning variance as Stage 1 (sigma_d = 0.15, Stage 1 section 8). The owner must confirm the recomputed value before freezing. Any gate failure gives "cannot be established", not a null.

## 5. Analysis

- Primary: H2 as in section 2, with the bootstrap percentile interval (2,000 resamples, cluster by group).
- Secondary: gain with the key-letter removal and without it, reported side by side so that the cost of the control is visible.
- Everything descriptive is labelled as such.

## 6. Open decisions for the owner (must be answered before freezing)

1. Whether projection of one key-letter direction (per layer) or a small subspace is the control (the first is simpler and is the proposal here).
2. Whether a second, independent instruction (not B') is included to test generality of the Stage 1 finding. Not included in this draft, because it adds items and a second calibration.
3. Sample size: the draft keeps the Stage 1 size (7,500 items) to reuse the calibration. Any smaller size needs a power justification.

## 7. Compute and scope

Same model (Gemma 3 4B IT), same layer, same prompt format as Stage 1, so the run needs the local lab machine with the original model weights and the Gemma Scope 2 layer-17 SAE only if SAE features are used (they are not in this draft). Estimated run time is comparable to Stage 1 (about 70 minutes of generation for 22,500 answers, from the Stage 1 `run_summary`). Not measured on the current machine.

## 8. What this would not establish

No causal role of the state (no ablation is part of this draft). No detector of objective-following. No claim about other instructions, models or layers.
