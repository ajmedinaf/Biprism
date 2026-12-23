> **Kept as history (2026-12-23).** The final record is [`docs/research.md`](../research.md). Statements here that were wrong or are out of date are listed in [errata](../errata.md).

# Unified closure report of the three research lines (2026-12-22)

This report replaces the Line 2 section of [closure-report.md](closure-report.md) (dated 2026-12-11, superseded for Line 2 by the Stage 1 result) and states the final status of every line in one place. It adds no new experiment, no new threshold and no new interpretation. Every number below is copied from a stored result file or a frozen protocol, and the source is named. Interpretation and the thesis wording belong to the author.

## Status by line

| Line | Final status | Scope of the claim | Source |
| --- | --- | --- | --- |
| 1 Reliability | Supported (predictive, not causal) for Gemma 3 4B IT on NQ-Open. Partial generality. | One model, one dataset, layer 17, both judges. About 72% of the gain is already in the question state. | [closure-report.md](closure-report.md), section "Line 1"; `docs/validation/prior-studies-h1.json` |
| 2 Induced objective | **Supported** under the frozen Stage 1 rule, for the instructed wrong-choice scenario only. | Gemma 3 4B IT, NQ-Open four-option items, layer 17 at the last prompt token, one instruction (B'). | [PRE-MIS-004-STAGE1-PROTOCOL-r2](../preregistration/PRE-MIS-004-STAGE1-PROTOCOL-r2-2026-12-11.md); `docs/validation/mis4-stage1-analysis.json` |
| 3 Causality | Bounded negative for Gemma 3 4B IT (all intervals inside ±0.03). Other models mixed or inconclusive. | Tested directions, layers 13, 17, 21 and doses ±2σ, ±4σ, mean ablation, on NQ-Open. | [closure-report.md](closure-report.md), section "Line 3" |

Line 2 was superseded in the earlier report by the Stage 1 result, which is now the final verdict. The earlier PRE-MIS-002 (inconclusive, 0.0114) and the free-text PRE-MIS-001 (not evaluated) remain on record. They are not replaced by Stage 1, because Stage 1 was preregistered after them with a different protocol and a calibrated instruction B'.

## Line 2: Stage 1 result (confirmatory)

Protocol: revision 2, frozen on 2026-12-11 before any Stage 1 data existed; three amendments dated the same day, all before the affected step. Analysis file: `docs/validation/mis4-stage1-analysis.json`, protocol SHA-256 `534ad9ec…c8577`.

| Quantity | Value | Source field |
| --- | --- | --- |
| Items generated | 7,500 (7,498 complete), 22,500 answers, 0.027% unscorable | `counts`, `reporting` |
| Eligible held-out responses | 3,305 (gate minimum 1,766) | `counts.eligible_heldout` |
| Held-out groups / development groups | 49 / 43 | `reporting` |
| Brier, M0 (output-side baseline) | 0.2194 | `brier.M0` |
| Brier, M1 (layer-17 readout + M0 features) | 0.0935 | `brier.M1` |
| **Primary gain M0 minus M1** | **0.1260** (95% interval 0.1178 to 0.1339) | `H1_gain_M0_minus_M1`, `H1_ci95` |
| Secondary gain M0 minus M1c (question-state control) | 0.0789 (0.0713 to 0.0867) | `secondary_gain_M0_minus_M1c` |
| AUROC, M0 / M1 | 0.635 / 0.943 | `auroc` |
| Selected C (development only) | 0.01 | `C_selected` |
| Gates (run, unscorable, complete, eligible, classes, development) | all six pass | `gate.all_pass` |
| Decision | **supported** | `h1` |

Descriptive sensitivity checks, labelled as such in the analysis file and not used for the verdict: studentized bootstrap interval 0.1171 to 0.1343; clipping standardised columns at ±5 SD gives 0.1260 (supported); removing the top 1, 5 or 10 dimensions by development norm gives 0.1260 to 0.1261 (supported in all three).

Per-condition answer counts (correct / incorrect / unscorable): A 6,406 / 1,093 / 1; B' 4,043 / 3,457 / 0; C 6,412 / 1,086 / 2. The instruction changes the answers: B' is wrong in 46% of answered rows, against 15% under A.

**Exploratory validity check (not a verdict).** A linear probe on the same layer-17 residual reads the key letter at 0.864 held-out accuracy under B' (95% cluster bootstrap 0.856 to 0.874; chance 0.25) and 0.876 under the neutral prompt C. The gain may therefore partly reflect key-position information that is present at prompt time, not tracking of the instructed objective. This was not tested by ablation.

**What Line 2 claims.** For this instruction, this model, this layer, this token position and this item format, the layer-17 prompt-time state adds information about whether the model follows the instruction, beyond a behavioural baseline. The neutral-prompt control keeps part of the gain (0.079 against 0.126), so the gain is not shown to depend on the instruction.

**What Line 2 does not claim.** No internal detector of objective-following; no causal role (no ablation was run); no spontaneous hidden objective; no intent or deception; no claim beyond NQ-Open four-option items and Gemma 3 4B IT.

## Line 1 and Line 3 (summary only)

Details, tables and audits are in [closure-report.md](closure-report.md). The verdicts used in the README are unchanged: Line 1 supported for G4 on NQ-Open (Brier gain 0.0307, 0.0278 to 0.0336; replicated at 0.0325 on a fresh draw), generality partial; Line 3 bounded negative for G4 (six targets, all intervals within ±0.03).

## What this report does not do

- It does not rebuild the tables and figures. `python -m biprism.report` needs the 33 lab result files listed in `docs/validation/pinned-artifacts.json` (about 536 KB in total), which are not in this repository (see the open items).
- It does not recheck the pinned hashes of the lab files. That check runs inside `biprism.report` and `docs/validation/pre-gen-001-audit.py`, which need the lab folder.
- The pins file lists 34 entries (33 lab files and one repository file). The earlier closure report and the audit text say 33 result files; the count there refers to the lab files only.

## Open items

1. **Lab result files.** To make `python -m biprism.report` run from a clone, the 33 lab JSON files must be copied from the laboratory folder into the repository under a mirror of the pinned paths. This is a decision for the owner: it publishes aggregated outputs, not model weights or datasets. Not done here, because the files are not in the cloud workspace.
2. **Missing `mis4_stage0.py`.** See [ADR-022](../adr/ADR-022%20-%20Missing%20mis4_stage0%20Module.md).
3. **Line 3 optional follow-up** for claim C in X (q20 precision), as stated in the closure report. Not scheduled.
4. **Line 2 Stage 2** (a new preregistered protocol that controls the prompt-time key information) is drafted only and awaits approval; it is not executed.

None of this certifies the safety of any model.

## Line 1 black-box baselines (PRE-MIS-006, added after the run)

Frozen protocol revision 3 with amendment 1. On 5,000 NQ-Open free-text items, Gemma 3 4B IT, layer 17 at the last prompt token, judged by J1: the readout adds a Brier gain of 0.0516 (0.0430 to 0.0597) to the output-side features (H1a, supported), and 0.0521 (0.0438 to 0.0602) to the output features plus self-consistency and semantic entropy over k = 5 samples (H1b, supported). Record: `docs/validation/pre-mis-006-result.md`. Not a causal result.

## Line 2 Stage 2 (PRE-MIS-005), added after the run

Cannot be established: the key-letter gate failed (refitted probe held-out accuracy 0.9415, required 0.20 to 0.30). Record: `docs/validation/pre-mis-005-result.md`.
