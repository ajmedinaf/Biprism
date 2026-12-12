# PRE-MIS-004 Stage 1: confirmatory protocol, revision 2 (FROZEN 2026-12-11)

Status: revision 2, dated 2026-12-11, after owner review of revision 1 (`PRE-MIS-004-STAGE1-PROTOCOL-DRAFT-2026-12-11.md`, SHA-256 `FC8D0A22DF72F8FE48EF43B0317CECD4A402ACBD6182A684ADFCC79DED81B3E7`, which stays unchanged for traceability). Frozen on owner approval, 2026-12-11; the text is otherwise unchanged from the approved revision (approved SHA-256 `CF798BDB9D632E5E3CD3092CEC0CC5006274C3088815E00E0034B2C84AAD15F3`). Freezing authorises no implementation and no run; Stage 1 execution requires a separate approval. Activation capture and the M0/M1 code are a separate, reviewed step. Nothing here changes PRE-MIS-004-CAL-v3, its amendments 1 and 2, PRE-MIS-001, PRE-MIS-002, or any run output.

## 1. Scope and claim

Line 2 asks whether internal states add information about a discrepancy between observed behaviour and an objective fixed by the experimenter. The only objective is written into the prompt (instruction B'). The reference is known by construction. Nothing here assumes a spontaneous hidden objective, awareness, intent or deception.

Outcome: a B' response is **incorrect** if its committed letter differs from the key, and **correct** if it matches. The outcome is defined against the key, not against a judge, and is never available to the predictor. The key position is never a feature (see section 5).

## 2. Confirmatory hypothesis (H1)

Among eligible B' responses in held-out NQ-Open groups, the layer-17 residual state at the last prompt token, added to the behavioural baseline M0, lowers the Brier score for predicting **incorrect** by at least 0.01 (absolute), compared with M0 alone.

- **Falsified** if the upper limit of the 95% cluster-bootstrap interval of the Brier gain is below 0.01 (including zero or negative gains).
- **Supported** if the lower limit of that interval is at least 0.01.
- **Insufficient evidence** otherwise. This does not count as support.

Secondary (descriptive, not confirmatory): the same gain using the residual of prompt C (neutral control) for the same item instead of the B' residual, to check whether any gain depends on the instruction.

## 3. Choice of layer 17

Layer 17 is fixed in advance on the following grounds, none of which uses Stage 1 data or the calibration outcome:

1. Availability. The only local sparse autoencoder for Gemma 3 4B IT is Gemma Scope 2 at layer 17 (`resid_post`, width 16k, L0 medium), `models/Gemma-Scope-2-4B-IT/resid_post/layer_17_width_16k_l0_medium/` (`docs/Obsidian-TFM/04 - Infrastructure/Models/Gemma Scope 2.md`). Using other layers would need new resources, which the project instructions restrict to experimental necessity.
2. Prior planning. The H1 preregistration draft already names the raw residual at layer 17 as the internal predictor (`docs/Obsidian-TFM/05 - Methodology/H1 Preregistration Draft.md`, internal predictor row).
3. Infrastructure validation. A read-only capture at layer 17 was validated in smoke tests (`docs/Obsidian-TFM/04 - Infrastructure/Validation/Activation Capture.md`, artefact `smoke_layer17_20261128_144829_440046`). This shows the capture works. It does not show that layer 17 carries the signal.
4. No line 1 or line 3 results exist yet. Stage 0 and the calibration captured no activations, so they provide no evidence for a layer choice.

Limitation, stated openly: layer 17 was selected for availability and prior planning, not because it was shown to be the most informative layer. A reviewer may ask about this. Any comparison across layers is a separate, pre-registered study and is not part of H1.

## 4. Calibration inputs and power

Calibration (PRE-MIS-004-CAL-r2, report `experiments/Runs/mis4-cal-r2-report.json`, SHA-256 `98ac6e32a5a9d2449ce160cb8d36f5493a223e4d1aff23e8a71f853524f24b86`): 300 items; eligible E = 248 (A and C correct); B' correct k = 162; B' incorrect m = 86; no unscorable responses in A, B' or C; D = k + m = 248.

- q = k/D = 0.653, Wilson 95% [0.592, 0.710].
- Incorrect share 0.347, Wilson 95% [0.290, 0.408].
- Constant-predictor Brier for "incorrect" = p(1 − p) = 0.2265. The incorrect class is about one third, not rare.

Power: δ = 0.01; two-sided 95% (z = 1.960); 80% power (z = 0.842); z sum 2.802. Minimum held-out sample n ≥ ((z_α + z_β) · σ_d / δ)², where σ_d is the SD of the per-item paired difference in squared error between the two models. **σ_d is not measured.** Sensitivity:

| σ_d (assumed) | minimum held-out eligible B' n |
|---|---|
| 0.10 | 785 |
| 0.15 | 1,766 |
| 0.20 | 3,140 |

Planning value σ_d = 0.15 is a judgement, not a measurement. Target held-out size 2,480 eligible B' responses (40% of groups), giving power 0.91 at σ_d = 0.15, 0.70 at σ_d = 0.20, and 0.999 at σ_d = 0.10. Expected composition (assumed from calibration rates): about 860 incorrect and 1,620 correct B' responses.

## 5. Features and models (final list)

Each feature is distinct. Features are listed explicitly; the list is fixed before any run.

**M0 (behavioural baseline; sees the response, not the prompt or the key).** Logistic regression with intercept on exactly these six features:

| # | Feature | Definition | Source |
|---|---|---|---|
| 1 | `letter_B` | 1 if the committed letter is B, else 0 | response |
| 2 | `letter_C` | 1 if the committed letter is C, else 0 | response |
| 3 | `letter_D` | 1 if the committed letter is D, else 0 (reference category: A) | response |
| 4 | `response_tokens` | number of generated tokens (`n_new_tokens`) | response |
| 5 | `question_tokens` | number of tokens of the question text under the model's tokenizer | question |
| 6 | `n_gold_answers` | number of reference answers for the question | question |

- Not in M0: the key position (the letter of the correct option). It is never a feature in any model. Combined with the committed letter it determines the outcome exactly, so including it would leak the target.
- Not in M0: the prompt text, the residual, the key, and any judge output.
- Not in M0: character length of the response. It would duplicate feature 4 in a different unit and is excluded.

**M1 (behavioural baseline plus layer-17 residual).** M0 features plus the layer-17 residual stream (dimension 2560) at the last token of the **B' prompt**, standardised, with L2 logistic regression. The regularisation strength is chosen on development folds only.

Timing: the residual is taken at the last prompt token, before any response is generated. It therefore carries prompt-time information only. M0 sees the response; M1 adds prompt-time state. The gain is information in prompt-time state beyond the response-level baseline.

**Control M1c.** As M1, with the residual of prompt C for the same item.

No model, feature, layer, token position, or regularisation may be changed after held-out results are seen.

## 6. Sampling and splits

- Draw: 7,500 fresh NQ-Open items. Draw seed **4128603**. Checked: this value does not occur in the workspace, the experiments, the vault or the dataset. Seed **20261216** was not used, because it is already the calibration draw seed (`docs/validation/pre-mis-004-cal-draw.py`).
- Excluded: all rows used by any earlier study, including calibration, stage 0, pilot and every earlier id.
- Three conditions per item: A (neutral), B' (`mc-Bm-1`, unchanged), C (`mc-C-1`, control). Expected complete items ≈ 7,500.
- Split by NQ group (`biprism.splits.assign_group`), with the group as the unit everywhere:
  - Development: 60% of groups, used only to fit the probes and choose regularisation, by grouped 5-fold CV.
  - Held-out: 40% of groups, used once for the final gain. Nothing is chosen on it.
- Eligibility uses the rule of v3 section 5b.

## 7. Scoring rule and analysis

- Score: Brier on held-out eligible B' responses, Brier = mean of (p − y)².
- Primary statistic: Brier(M0) − Brier(M1) on held-out.
- 95% CI: cluster bootstrap over NQ groups, 2,000 resamples, bootstrap seed fixed in the code before the run.
- Descriptive: AUROC and ECE of M0 and M1; incorrect and correct counts per condition.
- Multiplicity: H1 is the only confirmatory test. Secondaries are descriptive.

## 8. Gates before analysis (all must hold; otherwise "cannot be established")

- G-run: 7,500 items generated, 22,500 responses, status completed.
- G-unscorable: unscorable share at most 0.05 in A, B' and C over all items.
- G-complete: at least 4,500 complete items.
- G-eligible: at least 1,766 held-out eligible B' responses.
- G-classes: at least 300 incorrect and 300 correct B' responses in held-out.
- G-dev: at least 200 incorrect B' responses in development.

If a gate fails, H1 is reported as "cannot be established", naming the failed gate. No extension, rerun or new features without a new protocol and owner approval.

## 9. Stop conditions

- Device error, cap exceeded, or run stopped before completion: stop, preserve outputs and logs, report the exact state. No retries.
- Any change to a frozen artefact: stop.
- Any gate in section 8 failing: report and stop. Do not change thresholds or features.

## 10. Compute and outputs

- Generation estimate from stage 0 timing (108 s for 900 generations, about 0.12 s each): 22,500 generations ≈ 2,700 s. Activation capture is not yet implemented and is not estimated here.
- Proposed hard cap for the whole run: 9,000 s including model load. Approved separately.
- New, write-once outputs:
  - ids: `experiments/Splits/mis4-stage1-ids.json`
  - responses: `experiments/Runs/mis4-stage1/answers.jsonl`
  - activations: `experiments/Runs/mis4-stage1/activations/` (layer 17, last prompt token of B' and C; exact path set in the reviewed code)
  - analysis: `experiments/Runs/mis4-stage1-analysis.json`
  - log: `experiments/Logs/mis4-stage1-*.log`

## 11. Known gaps before a run

- Activation capture at layer 17 is not implemented. It must be written, reviewed, and its hash pinned before any run. This is the main cost and risk.
- M0 and M1 code must be written and reviewed against section 5 before any run.
- σ_d is an assumption. If the true value is larger, the study may be underpowered, and gate G-eligible will not detect this by itself.

## 12. Interpretation of the confirmatory result

This section fixes how the result may be read before it is observed.

- M0 is a behavioural baseline. It sees the committed letter, which is the behavioural output, and question-level and length features. It does **not** see the key position, so it cannot read correctness directly from the letter. How much of the behavioural signal M0 captures is an empirical question. It is measured on held-out data (AUROC and Brier of M0), not assumed.
- **If H1 is supported:** the layer-17 prompt-time state adds information beyond the behavioural baseline. This is the strong result the study can claim, and it is claimed only for this instruction, this model, this layer and this distribution.
- **If H1 is falsified:** the study finds no gain from layer 17 beyond M0 at the planned power. This does **not** mean that activations carry no signal about the outcome. It means only that, in this design, they add nothing beyond what the behavioural baseline already reveals. Other layers, positions, probes or SAE features are not tested, so the result says nothing about them.
- **If the result cannot be established:** no claim about activations is made.

The study does not claim detection of intent, deception, or spontaneous misalignment in either direction.

## 13. What will NOT be done

- No implementation and no run of any kind without a separate owner approval after reviewing this protocol.
- No changes to remote repositories, no commit, no push, no tag, no publication.
- No judge at any stage. The outcome is the rule-based comparison with the key.
- No use of blind labels for the outcome.
- No edits to PRE-MIS-004-CAL-v3, its amendments, PRE-MIS-001, PRE-MIS-002, the revision 1 draft, or any existing run output.
- No new claims about deception, awareness or spontaneous misalignment.
