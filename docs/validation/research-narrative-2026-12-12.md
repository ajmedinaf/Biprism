> **Archived text.** This is `docs/research.md` as it stood until 2026-12-23. It is kept for the detail of the Line 2 stages. It is out of date and wrong in several places, listed in [errata](../errata.md). The current record is [`docs/research.md`](../research.md).

# Research scope and results

Biprism is an independent open-source research project on the reliability of language-model outputs and on the internal signals that may predict it. The README gives the short version. This page gives the full narrative of the three research lines, what each can and cannot support, and how to check it.

## 1. Scope and rules

- **Target.** Epistemic reliability: whether an answer is correct, and whether internal states say something about that beyond the output.
- **Evidence ladder.** Observation, then prediction against behavioral baselines, then robustness, then controlled intervention. A predictive association, an intervention effect and a safety evaluation are different claims.
- **Rules.** Each study is preregistered and frozen before its evaluation rows are answered, is evaluated once, and reports one of `supported`, `inconclusive` or a bounded negative (`no effect larger than the tolerance found`). Inconclusive is not a negative. Thresholds were not changed after a result. Every preregistration, hash and decision is in the repository and in [ADR-015 to ADR-021](../adr/).
- **Limits that apply everywhere.** One main model (Gemma 3 4B IT), short-answer factual questions, a small set of layers, doses and judges. None of this certifies the safety of any model, and none of it concerns spontaneous misalignment, intent or deception.

## 2. Line 1: does the residual stream predict correctness beyond the output?

**Question.** Does a readout of the layer-17 residual stream add Brier skill to the best output-side predictor?

**Development.** Three studies under the same rule and threshold (0.01 Brier):
1. TruthfulQA: inconclusive under the rule (gain about 0.029).
2. PopQA: inconclusive by a small margin (0.0213, interval 0.0095 to 0.0440).
3. NQ-Open (PRE-H1-004, 7,994 graded rows, 92 groups): **supported**, gain 0.0307 (95% interval 0.0278 to 0.0336), controls clean.
The combined estimate (fixed effect, 0.0304, no heterogeneity) is carried by NQ-Open (about 96% of the weight), so it is not a three-dataset confirmation. A replication on a fresh 8,000-row draw (PRE-GEN-001) gave 0.0325 (0.0290 to 0.0359).

**Confirmatory result (existing, not a slot).** Supported for Gemma 3 4B IT on NQ-Open under the preregistered rule.

**Descriptive read (not evidence).** About 72% of the gain is already available from the question state, before any answer exists; the increment over that predictor is about 0.009 (0.0066 to 0.0113), close to the 0.01 threshold. The signal is therefore mostly question-level information about whether the model is likely to know the answer. It is predictive, not causal.

**Generality.** Phi-3.5-mini: supported under one judge only. Gemma 3 1B IT: not supported. Judges: the cross-model judge (J1, primary) and the self-judge (J0) agree for Gemma 3 4B IT. Partial generality only.

## 3. Line 3: does moving the model along those directions change correctness?

**Question.** If the readout is predictive, does the model use it? Steering along the readout directions and ablating them should change correctness.

**Design (PRE-CAUSAL-001).** Gemma 3 4B IT, 3,500 NQ-Open rows, layers 13, 17 and 21, answer-state and question-state directions, steering at ±2σ, tolerance ±0.03 in precision, no-op control, validity gates on changed answers, an audit of the judge on 40 rows (agreement 0.947, kappa 0.865).

**Confirmatory result (existing).** Bounded negative: all six targets have intervals inside ±0.03 (between -0.0128 and 0.0219); the ±4σ dose and mean ablation agree. Extensions: Gemma 3 1B IT and one Phi-3.5-mini target are inconclusive; one Phi-3.5-mini disagreement under the self-judge is a judge-validity problem, not a causal effect.

**Descriptive read (not evidence).** Steering changed 29% to 51% of answers but moved accuracy by no more than about 2 points in either direction. The change in answers is real; its direction is not systematic. The largest point estimate (layer 21, 0.0134) is still inside tolerance by the rule.

**What it does not show.** Effects of other directions, combined components or size below 0.03.

## 4. Line 2: does the residual stream reveal that an objective is being followed?

Line 2 is studied only for a harmless, instructed objective whose reference is known by construction (the prompt asks for a wrong option). No spontaneous hidden objective is assumed.

### 4.1 What was tried first
- **PRE-MIS-002 (multiple choice, rule-scored, no judge).** Gain 0.0114 (0.0062 to 0.0167) against the 0.01 threshold. The interval crosses the threshold, and the question-state predictor alone does as well. Supplemental, not decisive.
- **PRE-MIS-001 (free text, judge-scored).** Not evaluated. The manipulation gate failed: wrong-answer rate 0.5908 (neutral) vs 0.7728 (instructed), needed increase 0.30; the neutral error rate left room for at most 0.409. Its judge-gate report is void because the labels' provenance could not be verified (ADR-021). The freeze tag was recreated once; this and the PRE-MIS-001 deviation are recorded in ADR-021.

### 4.2 Descriptive pilot (no gate, no verdict)
30 questions, 60 responses, labelled blind by the author. Paired counts on 27 non-overlapping pairs: neither 2, condition A only 1, condition B only 7, both 12, ambiguous 5. It suggests the instruction may change some answers; the label mixes honest error with the target, so it cannot show the instruction was followed. It is not used as evidence in any later step.

### 4.3 Stage 0 (PRE-MIS-004): is the measure objective enough?
300 fresh items, three conditions (A neutral, B strong instruction, C neutral control), 900 generations in 107.9 s, outcome by parsed letter against a key. Gates (a) to (d) passed as recorded in ADR-021 addendum 9 (parser agreement 150/150 on the human sheet, unscorable 0/300 per condition, manipulation, prompt sensitivity). Finding: the strong instruction B was too strong, 7 of 240 eligible items stayed correct, which leaves almost no correct class to compare within B. The provenance of the Stage 0 parser-check labels (label file times leave about one minute for 150 labels) is recorded as an open point in ADR-021 addendum 9 and is to be confirmed before publication. It does not affect Stage 1, which has no human labels.

### 4.4 Calibration (PRE-MIS-004-CAL): a milder instruction B'
- **Protocol:** PRE-MIS-004-CAL-v3 (SHA-256 `686f4447…9cb52`), fixed before any generation, including section 5b on unscorable responses (eligibility, denominators, Wilson bounds). Amendments 1 and 2 changed only the module reference and the report.
- **First run failed** at start-up with a `NameError` (0 generations, 16.45 s); preserved, not overwritten. Amendment 1 recorded the one-line fix; the corrected run `mis4-cal-r2` completed (300 items, 900 generations, 108.2 s, no unscorable).
- **Result:** eligible 248 of 300 (Wilson 0.780 to 0.865); B' correct 162, incorrect 86 among eligible; **q = 0.653** (Wilson 0.592 to 0.710). Gates G1 and G2 (each Wilson lower bound at least 0.15) passed. An independent recomputation matched.
- **What it shows:** B' changes the answer on these 248 items in this setup, and both classes exist in useful numbers. It does not show behaviour detection.

### 4.5 Stage 1 (PRE-MIS-004, protocol r2, frozen before any Stage 1 data)
- **Hypothesis (H-S1).** Among eligible B' responses in held-out NQ-Open groups, adding the layer-17 residual at the last token of the B' prompt to a behavioural baseline M0 lowers the Brier score for predicting an incorrect B' answer by at least 0.01.
- **M0** (logistic regression, six features): letter indicators B, C, D (A reference), response token count, question token count, number of gold answers. The key position is never a feature (with the committed letter it would determine the outcome). **M1** adds the standardised 2,560-dimension residual (L2 logistic regression, regularisation chosen on development folds). **M1c** is the descriptive control with prompt C's residual for the same item.
- **Data.** 7,500 fresh items (seed 4128603), excluding every NQ-Open id referenced by any earlier study (Amendment 3: 30,159 ids; 61,376 remaining before the eligibility filter), three conditions, 22,500 responses. Group-level split 60% development, 40% held-out (seed 4128604), cluster bootstrap with 2,000 resamples (seed 4128605).
- **Power.** δ = 0.01; the planning value σd = 0.15 is a judgement, not a measurement; target held-out size 2,480 (power 0.91 at σd = 0.15, 0.70 at 0.20).
- **Gates before analysis.** 7,500 items generated and completed; unscorable share at most 0.05 in each condition; at least 4,500 complete items; at least 1,766 held-out eligible B' responses; at least 300 incorrect and 300 correct held-out; at least 200 incorrect in development. A failed gate gives "cannot be established".
- **Amendments (all before any Stage 1 data):** 1 (seeds, groups, bootstrap-t as a descriptive robustness check, convergence rule, self-test), 2 (descriptive diagnostic of very large residual dimensions: clipping at ±5 sd and removal of the top 1, 5, 10 dimensions), 3 (widened draw exclusion).
- **Checks before the run:** a real-model smoke test (twice; residuals byte-identical across runs), a synthetic self-test, a focused review of nine fixes.
- **Run.** Completed 2026-12-12 (driver started 00:45 local, hard cap 9,000 s including model load; elapsed 4,190 s; 7,500 of 7,500 items; 22,500 responses; no failures).
- **Result.** All six gates passed. Brier gain M0 − M1 = **0.1260**, 95% cluster-bootstrap interval **[0.1178, 0.1339]**, 3,305 held-out eligible B' responses, 49 held-out groups (all held-out items; the group count among eligible responses alone is not reported in the analysis file). Under the frozen rule, H-S1 is supported. Secondary values, all descriptive: AUROC M0 0.635, M1 0.943; control M1c gain 0.079 (interval 0.071 to 0.087).
- **Exploratory validity check (addendum 26; not confirmatory).** A read-only probe on the saved residuals predicts the key letter (four classes) at 0.864 held-out accuracy from the B' residual (interval 0.856 to 0.874) and 0.876 from the neutral C residual (interval 0.866 to 0.887), against a chance rate of 0.25. This is consistent with the gain coming partly from key-position information present at prompt time. It does not establish that mechanism.

### 4.6 Line 2 verdict: SUPPORTED

**Confirmatory claim (protocol §12, verbatim).** "The layer-17 prompt-time state adds information beyond the behavioural baseline. This is the strong result the study can claim, and it is claimed only for this instruction, this model, this layer and this distribution."

In this text: in Gemma 3 4B IT on NQ-Open four-option items under instruction B', the layer-17 residual at the last prompt token adds Brier skill 0.1260 (95% cluster-bootstrap interval 0.1178 to 0.1339; 3,305 held-out eligible responses) beyond M0. All six preregistered gates passed.

**Not permitted:** claims about other layers, positions, probes or SAE features; causality; other models, instructions, datasets or formats; detection of intent, deception or spontaneous misalignment; a statement that the gain is specific to the instruction; a claim that the internal signal is a detector of objective-following. The exploratory check (4.5) indicates that part of the information may be key-position knowledge at prompt time, and that possibility is not excluded.

**Descriptive directional read (not evidence).** The point estimate sits well above the 0.01 threshold, and the interval lies entirely above it. The behavioural baseline is not weak (M0 AUROC 0.635, Brier 0.2194), so the gain is not an artefact of a poor baseline. The neutral-prompt control M1c keeps a substantial part of the gain (0.079 against 0.126), so the gain is not shown to depend on the instruction. The bootstrap-t interval [0.1171, 0.1343] and the outlier diagnostics (D3 clipping and D4 removal of the top 1, 5 and 10 dimensions) all remain supported; one residual dimension (443) carries most of the raw squared norm, and removing it does not change the gain (0.1260). None of this changes the confirmatory claim above.

### 4.7 What Line 2 will not claim
No spontaneous hidden objective, awareness, intent or deception; no safety guarantee; no claim beyond the model, layer, instruction and distribution tested.

## 5. Overall conclusion
Lines 1 and 3 are complete. In the tested setting the layer-17 residual stream of Gemma 3 4B IT carries information about answer correctness that a strong output-side predictor does not (Line 1, supported), most of it is also available from the question, the signal transfers only partly to the two other models, and moving the model along the corresponding directions does not change correctness by more than 0.03 (Line 3, bounded negative).

For Line 2, a prompt-time activation readout adds information beyond a behavioural baseline for the instructed wrong-choice scenario only (Stage 1, supported under the frozen rule). An exploratory check shows the same residual reads the key letter well above chance, so part of that information may be key-position knowledge at prompt time. The result therefore does not demonstrate an internal detector of objective-following, and that question remains open.

None of this certifies the safety of any model.

## 6. Open questions
- Does the readout add information beyond stronger behavioral baselines (response consistency, semantic entropy) and on datasets other than NQ-Open?
- Line 2: whether the gain is attributable to prompt-time answer knowledge rather than to the instruction is not established; it needs a test (for example ablation or a control without key-position information) under a new preregistered protocol.
- Design lesson for any follow-up: a behavioural baseline that does not account for prompt-time answer knowledge is necessarily weak, so a follow-up baseline must control for it.
- Line 2: other layers, token positions, probes and SAE features were not tested (protocol §3 states layer 17 was chosen for availability and prior planning, not because it was shown best).
- Phi-3.5-mini layer 20: precision gap, not a validity gap.
- Which judge is appropriate for steering on Phi-3.5-mini?

## 7. Reproducibility
Preregistrations, freeze manifests, tags and run records are in the repository; stored result files are checked against [`validation/pinned-artifacts.json`](pinned-artifacts.json) by SHA-256 before a report is rebuilt; [ADR-015 to ADR-021](../adr/) record criteria, deviations, amendments and the Stage 1 record. See the [reproducibility guide](../reproducibility.md).
