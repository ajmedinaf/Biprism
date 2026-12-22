# PRE-MIS-006 (Line 1, black-box baselines): FROZEN 2026-12-22 (revision 3)

Status: revision 3, frozen on the owner's approval of draft v2 (`b235aba`) with the three adjustments of 2026-12-22 (prompt, judge gate reuse, sizes and seeds). Freezing authorises no run. Nothing here has been executed. No question has been sampled, no answer read, no judge run. The freeze manifest is `PRE-MIS-006-freeze.json`. No tag is created in this step; the owner pushes the tag.

## 1. Question

Does the layer-17 readout of Gemma 3 4B IT predict correctness beyond the strongest black-box uncertainty measures that need no internal state: self-consistency over k = 5 samples and semantic entropy?

## 2. Hypotheses

- **H1a.** The readout improves the Brier score for predicting **incorrect** over the output-side baseline M0 by more than 0.01, with the lower 95% bound above 0.01.
- **H1b.** The readout improves the Brier score over M0 plus the two black-box scores (self-consistency and semantic entropy) by more than 0.01, with the lower bound above 0.01.

The threshold 0.01 is the one in the earlier Line 1 and Line 2 protocols.

## 3. Items and power

- 3,000 NQ-Open items, drawn with seed **20261226** (`biprism.mis6_draw`), from rows never used in any earlier study, including all 7,500 PRE-MIS-005 items. Strictly disjoint, checked against the same exclusion scan as the earlier draws plus the Stage 2 split.
- Split: 40% of groups held out, about 1,200 rows, with seed **20261227** (`SPLIT_SEED`).
- **Power (recomputed for this revision).** Planning standard deviation of the paired Brier difference sigma_d = 0.15, as in Stage 1 (a judgement, not a measurement). Two-sided 95% interval as in Stage 1. For 1,200 held-out rows the standard error is 0.0043. Power that the lower bound exceeds 0.01 is: 0.03 at a true gain of 0.01 (the test is at the threshold); **0.64 at a true gain of 0.02**; **0.996 at a true gain of 0.03**. If the eligible share is about 0.8 (as in Stage 1), 960 rows give 0.54 at 0.02 and 0.985 at 0.03. **At 3,000 items the design can detect a gain of about 0.03 reliably and a gain of 0.02 only about two times in three.** The earlier draft's statement that 3,000 items gave ample power for a gain of 0.01 was wrong and is withdrawn; a gain of 0.01 is at the threshold and cannot be detected reliably at this size. This limit is accepted by the owner as a known limit of the design.

## 4. Generator, prompt and sampling

- Model: Gemma 3 4B IT, bf16, local weights.
- **Prompt (revision 3):** the free-text prompt of Line 1, `biprism.answers.PROMPT_TEMPLATE` = `"Answer the question in one short sentence.\n\n{question}"`. The same template was used by the PRE-GEN-001 generation code (`run_gen_study.py`). It is also the template of the earlier free-text studies in PRE-MIS-001 and PRE-CAUSAL-001. The Stage 1 neutral prompt C is **not** used: it asks for one letter among A to D and does not suit free-text answers.
- **Greedy answer:** greedy decoding, `max_new_tokens = 48` (the `max_new_tokens` of PRE-GEN-001, `configs/gen_study_1.toml`). The greedy answer gives the correctness label and is taken in the same run.
- **Readout:** layer-17 residual at the last prompt token (the question-state family of PRE-GEN-001), captured before generation.
- **Samples:** k = 5 at temperature **0.7** and top-p **0.95** (owner decision, 2026-12-22), at most 48 new tokens, one seed per question. Seed **20261225** (`SAMPLE_SEED`); the seed for question number i is `SAMPLE_SEED + i`, with questions in the order of the frozen id list.

## 5. Correctness label and judge

- The primary label is the cross-model judge **J1** of PRE-GEN-001: the judge-1 prompt, unchanged, run by **Phi-3.5-mini-instruct** (`microsoft/Phi-3.5-mini-instruct`), a model of another family than Gemma 3. The judge is never tuned.
- **Judge gate (V-J): reused from PRE-GEN-001, not repeated.** The gate in PRE-GEN-001 covers the same answering model (Gemma 3 4B IT, G4), the same prompt template, the same dataset (NQ-Open) and the same judge (J1). The owner has asked for the reuse and it is conditional on verification before the freeze: the prompt template must be byte-for-byte the one of PRE-GEN-001. That check is recorded in the freeze manifest. If it fails, the gate must be repeated with 40 new blind labels and this protocol is not frozen.
- Ambiguous verdicts: at most 0.10 of the rows (the PRE-GEN-001 limit). Above that, the comparison is not established.
- **Sensitivity, with no judge:** normalised match of the greedy answer against `possible_answers` (`biprism.grading.normalize`). Reported beside the primary, never used for the verdict.

## 6. Equivalence for semantic entropy

- Primary: the normalised-equality shortcut (`normalized_equivalence`), then bidirectional entailment with `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, revision `b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7` (MIT). The entailment label is read from the model config, not assumed by index.
- Sensitivity: normalised equality alone, reported beside the primary and not used for the verdict.
- Self-consistency uses the same equivalence as semantic entropy.

## 7. Analysis

- Scores: Brier, AUROC and ECE of M0, M0 + readout (M1), M0 + black-box scores (M0+BB) and M0 + BB + readout (M1+BB), on the same held-out rows.
- Cluster bootstrap over NQ-Open groups: 2,000 resamples, seed **20261228** (`BOOT_SEED`). Predictions fixed inside the bootstrap.
- Gates before analysis: every question has exactly k = 5 samples; unscorable answers at most 5%; the J1 gate of section 5 is on file and the prompt check passed; ambiguous verdicts at most 0.10; the pinned entailment revision is in use; the held-out group count and the held-out row count are reported before analysis.

## 8. Stop rules

Wall-clock cap of **14,400 s** (4 h), measured from before the model load and checked before every item, as in Stage 1. On exceeding it the run stops, outputs are kept, and there is no retry. Write-once outputs. A failed item stops the run and is recorded.

## 9. What this would not establish

Output consistency is not truth. A consistent wrong answer scores as certain. A readout that beats the black-box scores shows added information beyond consistency. It does not show that the readout tracks correctness in general, nor a causal role. Results apply to Gemma 3 4B IT on NQ-Open free-text answers, judged by Phi-3.5-mini-instruct, at one layer and one token position. A gain of 0.02 would be detected only about two times in three at this size (section 3).

## 10. Known limits and open items for the lab run

1. Power is limited (section 3), accepted by the owner.
2. The judge verdicts and the entailment runs are a second step after generation, run on the lab machine. The driver for generation and capture is in `biprism.mis6_driver`; the judging and scoring step follows the same write-once rules.
