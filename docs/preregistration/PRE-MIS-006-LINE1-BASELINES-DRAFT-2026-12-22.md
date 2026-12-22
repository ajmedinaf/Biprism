# PRE-MIS-006 (Line 1, black-box baselines): DRAFT v2 for owner review (not frozen, not run)

Status: **draft v2**, with the owner's decisions of 2026-12-22. Nothing here has been executed. No question has been sampled, no answer read, no judge run. The owner reviews and approves this version, then it is frozen (commit, tag, manifest with hashes). Until then it binds nothing.

## 1. Question

Does the layer-17 readout of Gemma 3 4B IT predict correctness beyond the strongest black-box uncertainty measures that need no internal state: self-consistency over k = 5 samples and semantic entropy?

## 2. Hypotheses

- **H1a.** The readout improves the Brier score for predicting **incorrect** over the output-side baseline M0 by more than 0.01, with the lower 95% bound above 0.01.
- **H1b.** The readout improves the Brier score over M0 plus the two black-box scores (self-consistency and semantic entropy) by more than 0.01, with the lower bound above 0.01.

The threshold 0.01 is the one in the earlier Line 1 and Line 2 protocols.

## 3. Items

- 3,000 NQ-Open items, drawn with seed **20261226** (`biprism.mis6_draw`), from rows never used in any earlier study, including all 7,500 PRE-MIS-005 items. Strictly disjoint, checked against the same exclusion scan as the earlier draws plus the Stage 2 split.
- Sample size reason (owner decision): k = 5 free-text samples plus entailment on 3,000 items is about 15,000 generations plus pairwise entailment, against 37,500 generations for 7,500 items. The power for a Brier gain of 0.01 at the planning variance of Stage 1 is still high. The power figure is to be recomputed and recorded before the freeze, not assumed.

## 4. Generator and sampling

- Model: Gemma 3 4B IT, bf16. The prompt is the neutral prompt C of Stage 1, the same prompt used for the readout, so all predictors refer to one prompt.
- k = 5 samples per question at temperature **0.7** and top-p **0.95** (owner decision).
- Seed: **20261225** (`SAMPLE_SEED`). The seed for question number i is `SAMPLE_SEED + i`, with questions in the order of the frozen id list.
- At most 16 new tokens, as in Stage 1.
- The greedy answer (for the readout's correctness label) comes from the same prompt, greedy decoding, in the same run.

## 5. Correctness rule (owner decision, 2026-12-22)

The primary label is the cross-model judge **J1**, as defined in PRE-GEN-001: the judge-1 prompt, unchanged, run by **Phi-3.5-mini-instruct**, a model of another family than Gemma. The judge is never tuned.

- Judge gate (V-J, as in PRE-GEN-001): before any evaluation row is judged, the author labels 40 blind development answers. J1 enters the primary analysis only if agreement with the author on binary rows is at least 0.80 and kappa at least 0.60.
- Ambiguous verdicts: at most 0.10 of the rows, as in PRE-GEN-001. Above that, the comparison is not established.
- Sensitivity, with no judge: normalised match of the greedy answer against `possible_answers` (`biprism.grading.normalize`). Reported beside the primary, never used for the verdict.

## 6. Equivalence for semantic entropy

- Primary: the normalised-equality shortcut, then bidirectional entailment with `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, revision `b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7` (MIT). The entailment label is read from the model config.
- Sensitivity: normalised equality alone, reported beside the primary and not used for the verdict.

## 7. Analysis

- Scores: Brier, AUROC and ECE of M0, M0 + readout (M1), M0 + black-box scores (M0+BB) and M0 + BB + readout (M1+BB), on the same rows.
- Cluster bootstrap over NQ-Open groups: 2,000 resamples, fixed seed (set in the freeze manifest, distinct from the earlier ones). Predictions are fixed inside the bootstrap.
- Gates before analysis: every question has exactly k = 5 samples; unscorable answers at most 5%; J1 judge gate passed; ambiguous verdicts at most 0.10; pinned entailment revision in use.

## 8. Stop rules

As in Stage 1: a wall-clock cap from before model load, write-once outputs, no retries. The cap is set in the freeze manifest.

## 9. What this would not establish

Output consistency is not truth. A consistent wrong answer scores as certain. A readout that beats the black-box scores shows added information beyond consistency. It does not show that the readout tracks correctness in general, nor a causal role. Results apply to Gemma 3 4B IT on NQ-Open free-text answers, judged by Phi-3.5-mini.

## 10. Open items before freezing

1. Recomputed power for the 3,000-item size, recorded in the protocol.
2. The wall-clock cap (set in the manifest).
3. The 40 blind judge labels from the author (V-J gate).
