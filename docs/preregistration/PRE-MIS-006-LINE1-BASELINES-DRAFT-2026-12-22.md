# PRE-MIS-006 (Line 1, black-box baselines): DRAFT for owner review (not frozen, not run)

Status: **draft v1**. Nothing here has been executed. No question has been sampled and no answer has been read. The owner reviews and approves it before the freeze (commit, tag, hashes).

## 1. Question

Does the layer-17 readout of Gemma 3 4B IT predict correctness beyond the strongest black-box uncertainty measures that need no internal state: self-consistency over k = 5 samples and semantic entropy?

## 2. Hypotheses

- H1a: the readout improves the Brier score for predicting **incorrect** over the output-side baseline M0 by more than 0.01 with the lower 95% bound above 0.01 (as in Line 1).
- H1b: the readout improves the Brier score over a model that uses M0 plus the black-box scores (self-consistency and semantic entropy), by more than 0.01 with the lower bound above 0.01.

The threshold 0.01 is the one in the earlier Line 1 and Line 2 protocols.

## 3. Items

**Open decision for the owner.** Proposal: the 7,500 PRE-MIS-005 items, drawn from NQ-Open and disjoint from every earlier study (`mis5-stage2-ids.json`). Reusing them keeps the comparison on the rows of Stage 2. The alternative is a separate draw with a new seed. The items are not sampled for this protocol until the owner has chosen.

## 4. Generator and sampling

- Model: Gemma 3 4B IT, bf16, the Stage 1 prompt for the neutral condition C (the readout and the sample answers use the same prompt, so the comparison is on one prompt).
- k = 5 samples per question at temperature 0.7 and top-p 0.95 (owner decision, 2026-12-22).
- Seed: `SAMPLE_SEED = 20261225`. The seed for question number i is `SAMPLE_SEED + i`, with questions in the order of the frozen id list.
- Maximum 16 new tokens, as in Stage 1.
- The greedy answer (for the readout's correctness label) comes from condition C in Stage 1, not from the samples, so the outcome is defined the same way as in the earlier studies.

## 5. Equivalence for semantic entropy

- Primary: normalised equality shortcut, then bidirectional entailment with `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, revision `b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7` (MIT). Entailment label read from the model config, not assumed by index.
- Sensitivity: normalised equality alone, reported beside the primary and not used for the verdict.

## 6. Outcome and analysis

- Outcome: an answer is incorrect when its letter or short answer differs from the gold answer under the rule of the earlier studies. The rule is fixed here by reference, not by choice after the result.
- Scores: Brier, AUROC and ECE of each predictor, with a cluster bootstrap over NQ-Open groups (2,000 resamples, fixed seed). Predictions are fixed in the bootstrap.
- Gates: unscorable answers below 5%; every question gets exactly k = 5 samples; the entailment model is the pinned revision.

## 7. What this would not establish

Output consistency is not truth. A consistent wrong answer scores as certain. A readout that beats the black-box scores shows added information beyond consistency. It does not show that the readout tracks correctness in general, nor that it has a causal role.

## 8. Open items before freezing

1. Choice of items (section 3).
2. Dated decision on the gold-answer rule for free-text answers (the earlier studies used a multiple-choice letter rule; NQ-Open answers here are free text).
3. The lab run needs the Gemma tokenizer and chat template fixed in the protocol.
