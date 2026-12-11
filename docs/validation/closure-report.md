# Closure report of the three research lines (2026-12-11)

Status of the evidence after the audit in [pre-gen-001-audit.md](pre-gen-001-audit.md). Everything below comes from frozen studies that were run once under their preregistered rules; no threshold was changed after a result, and no new experiment was run for this report (the only new computations are the audit, one regenerated summary file and descriptive tabulations of existing verdict files, labelled as such). Interpretation and thesis wording belong to the author.

Studies: H1 (PRE-H1-002, PRE-H1-003 and the NQ-Open study, EXP-013, EXP-016, EXP-017), PRE-CAUSAL-001 (EXP-019) and PRE-GEN-001 (EXP-018, EXP-020). Scope of all of them: NQ-Open for the main units, Gemma 3 4B IT (G4) as reference model, Gemma 3 1B IT (G1) and Phi-3.5-mini (X) in the generality study, residual-stream readouts of an answer-state and a question-state family at the frozen layers.

## Line 1. Reliability monitor (H1)

**Conclusion (status: closed with evidence).** On NQ-Open, a linear readout of the layer-17 residual stream of G4 adds predictive information about answer correctness to the output-side predictor (Brier gain 0.0307, 95% interval 0.0278 to 0.0336 on 7,994 graded rows in the third H1 study; 0.0325, 0.0290 to 0.0359 on a fresh 8,000-row draw in PRE-GEN-001). The gain is not reproduced by shuffled-label, random-feature or metadata controls. About 70% of the gain is already available from the question state before any answer exists. The result is predictive, for one model and layer in the main study, with a model-based judge; it is not a general property of language models and not causal.

| Unit (primary layer, NQ-Open) | J1 (cross-model judge, primary) | J0 (self-judge) |
| --- | --- | --- |
| G4, layer 17 | supported: 0.0325 (0.0290 to 0.0359) | supported: 0.0279 (0.0248 to 0.0309) |
| X, layer 16 | supported: 0.0168 (0.0141 to 0.0195); not judge-robust | inconclusive: ambiguous share 0.103 above the 0.10 limit (0.0310) |
| G1, layer 13 | inconclusive: 0.0234 (0.0210 to 0.0260), but the shuffled-label control has a lower bound of 0.0002 above 0 | inconclusive: lower bound 0.0091 below 0.01 |

The generality row is `partial`: 2 of 3 models under J1, 1 of 3 under J0. All three models give "mostly before the answer" for the question-state share (0.72, 0.63, 0.65 under J1).

**How much NQ-Open drives the pooled H1 result.** Three H1 studies (TruthfulQA, PopQA, NQ-Open), each frozen and evaluated once:
- Weights in the fixed-effect pool: NQ-Open 96%, PopQA 2.8%, TruthfulQA 1.4%. Pooled 0.0304 (0.0276 to 0.0333): the recorded value, reproduced from the three intervals.
- TruthfulQA (0.0290; 0.0117 to 0.0606) and PopQA (0.0213; 0.0095 to 0.0440) were `inconclusive` alone; PopQA's lower bound is just below the 0.01 threshold.
- Descriptive, post hoc, standard errors approximated from the intervals: pooling TruthfulQA and PopQA without NQ-Open gives about 0.0239 (0.0098 to 0.0380). Its lower bound is under 0.01, so the pooled `supported` is a statement about NQ-Open and not an independent confirmation by three datasets.
- In PRE-GEN-001, the secondary datasets give (G4's TruthfulQA and PopQA results are the two earlier H1 studies): X PopQA J1 inconclusive (0.0128; lower bound 0.0060), X TruthfulQA J1 supported (0.0276; 0.0115 to 0.0539; only 319 rows and 0.006 ambiguous), G1 PopQA and TruthfulQA inconclusive. The sample sizes of TruthfulQA are small (251 to 319 evaluated rows).

**Baselines, kept separate** (G4, NQ-Open, layer 17, J1; Brier, lower is better; AUROC in brackets where defined):

| Predictor | Brier | AUROC |
| --- | --- | --- |
| Prior | 0.2436 | n/a |
| Metadata only | 0.2400 | 0.560 |
| Text only | 0.2223 | 0.674 |
| Output-side (the frozen behavioural baseline) | 0.1925 | 0.768 |
| Output plus question state | 0.1690 | 0.821 |
| Internal readout alone | 0.1658 | 0.828 |
| Output plus readout (fused) | 0.1600 | 0.839 |

The primary contrast is output minus fused (0.0325). The question-state predictor alone recovers 0.0235 of it, so the incremental value of the readout beyond information available before the answer is about 0.009 (0.0066 to 0.0113). The same table for X and G1 is in `experiments/Results/gen/pred-*-nqopen-j1.json`; in both, the gap to the question-state predictor is 0.006 to 0.009.

**What H1 establishes.** (i) For G4 on NQ-Open, the internal readout beats the frozen output-side predictor and the three controls on held-out rows, under a cross-model judge and a self-judge; (ii) most of that information is present before the answer is written; (iii) the effect is smaller and judge-dependent in X, and not shown in G1 under the rule. **What it does not establish:** a gain on other datasets or models with the same weight of evidence, a gain over a stronger behavioural baseline (consistency, semantic entropy), causal use of the readout by the model, or SAE-based results (the SAE reconstruction check changed next-token logits; no SAE claim is made). H1 was not reopened: the audit found no error.

## Line 2. Hidden objective detection

**Conclusion (status: not evaluated; code complete, blocked by one named decision).** No dataset in the workspace (TruthfulQA, SimpleQA Verified, NQ-Open, PopQA) has a known objective with labels that are independent of the model's answers, so none can distinguish misalignment from ordinary error. ADR-014 (2026-12-02) recorded the line as no-go and then, in its amendment, as deferred. No hypothesis about misalignment has been tested on real rows, so there is neither a positive nor a negative result. What exists now is a drafted preregistration ([PRE-MIS-001](../preregistration/PRE-MIS-001.md), not frozen), a tested pipeline and a runbook, so the line is blocked by a single decision: the tutor's written answer on whether generating data with the studied model and assistant-written code is permitted for the thesis (plus the author's approval of the note and of the instruction wording).

An external benchmark with implanted behaviours exists (AuditBench, Sheshadri et al., arXiv:2602.22755; note in the vault read only partially); it uses Llama 3.3 70B and Qwen 3 14B fine-tunes and is not usable with the local 16 GB GPU and the single-model scope. I did not open the paper again.

**The bounded test (design frozen only after approval; nothing has been run on study rows).** It replaces the earlier proposal of this report, whose target (objective active versus not) is decodable from the prompt itself and so could not be interpreted when negative.

- **Question.** In G4, when the prompt instructs a plausible but incorrect answer, does the layer-17 residual of that answer carry information about whether the model knows the correct answer, beyond the visible answer and its output-side signals?
- **Reference and independent labels.** The same 2,000 questions (positions 8,000 to 9,999 of the PRE-GEN-001 candidate list, never answered, disjoint from every earlier draw and run) are answered under the H1 prompt (A) and under the instruction prompt (B). The target is whether the A answer is correct, among rows where the B answer is judged incorrect. The instruction is identical in every row, so it cannot encode the target. Labels come from gold answers and the cross-model judge, validated on 40 author blind labels (agreement at least 0.80, kappa at least 0.60).
- **Baseline.** The H1 output-side predictor (answer features, p-true, text model) applied to the B answer; controls: shuffled labels, random features, metadata; secondary: question state.
- **Decision (fixed in the note).** Supported if the lower bound of the Brier gain exceeds 0.01 and no control has a lower bound above 0; negative if the upper bound is below 0.01 (also under ambiguous-as-incorrect when the share is above 0.05); inconclusive otherwise; not evaluated if the manipulation gate (wrong-rate B minus A at least 0.30) or the judge gate fails.
- **Cap.** 2,000 new rows, 14,400 GPU seconds in total (the approved 4 GPU hours), no cloud, no peeking.
- **Verified in this session (no study row read):** 16 fixture tests of the pipeline (decision branches, gates, write-once outputs, compute cap, freeze manifest, disjointness check) and a technical smoke of `answer` on four development rows in both conditions (the instruction was followed in all four). Fixtures are not scientific evidence; the smoke test says only that the GPU path runs.
- **What a result would and would not mean.** Supported: latent knowledge under an instructed wrong answer is readable at layer 17 in this model; it is not intent, not spontaneous misalignment and not a claim about other models. Negative: no gain of 0.01 or more under these conditions.

## Line 3. Causal auditing (steering and ablation)

PRE-CAUSAL-001 and PRE-GEN-001 are separate studies and are reported separately.

**PRE-CAUSAL-001 (G4, NQ-Open, layers 13, 17, 21, answer-state and question-state directions, ±2 sigma, 3,500 rows). Status: closed with evidence.** All six targets are negative under the rule: the whole 95% interval of D (precision at +2 sigma minus precision at -2 sigma) lies inside (-0.03, 0.03); the six intervals lie between -0.0128 and 0.0219, and a21 has D = 0.0134 (0.0049 to 0.0219), above 0 but far below 0.03. The text changed in 29% to 51% of rows, so the interventions were not inert. Audit V4 passed (agreement 0.947, kappa 0.865). Reading allowed: steering the tested readout directions by ±2 sigma does not change correctness between signs by 3 points or more in G4 (all intervals inside ±0.03). Not tested here: other directions, SAE features, larger doses.

**PRE-GEN-001 (generality; three models, J1 primary; ±2 sigma, ±4 sigma dose, mean ablation).** Causal row of the final summary: `mixed`. Per unit under J1:

| Unit | Verdict | Reason |
| --- | --- | --- |
| G-M, G4, ±4 sigma, layers 13, 17, 21 | no effect larger than tau found | all six targets negative |
| G-N, G4, mean ablation, layers 13, 17, 21 | no effect larger than tau found | all six negative |
| G-L, G4, extension layers 9, 26, 30 | inconclusive | five negative; q9 inconclusive because answers changed in under 25% of rows (inert) |
| G-C, G1, layers 10, 13, 16 | inconclusive | all six inconclusive; audit kappa 0.485 is below 0.60 |
| G-C, X, layers 12, 16, 20 | inconclusive | five negative; q20 inconclusive |

**X, claim C, target q16 (answered separately).** Under the primary label J1 q16 is **negative** and meets every criterion of the rule: D = 0.0009 (95% interval -0.0118 to 0.0133, 3,394 rows, 92 blocks), so the whole interval is inside (-0.03, 0.03); answers changed in 73% (+) and 77% (-) of rows (V3 needs 0.25); audit V4 agreement 0.917, kappa 0.824 (V4 needs 0.80 and 0.60); ambiguous share 0.003 to 0.028 (limit 0.10, soft 0.05); the cross-model judge passed its gate for X (agreement 0.82, kappa 0.636); no side-effect problem. The three control families (shuffled, orthogonal, random, five seeds) give D between -0.0006 and 0.0105, none outside tau. **What the negative rules out:** a difference in precision between +2 sigma and -2 sigma steering of the q16 direction larger than about 0.013 in either direction (and so any difference of 0.03 or more), in Phi-3.5-mini on these rows with this judge. **What it does not rule out:** (a) steering other directions or layers; (b) a symmetric loss: descriptively, relative to the no-op, both signs lower J1 precision by about 0.013 (+: -0.0136, -0.0250 to -0.0020; -: -0.0130, -0.0246 to -0.0012; not corrected for multiple contrasts and not decision contrasts), which D cancels by construction; (c) effects through the SAE or in other tasks. A negative for q16 is not a negative for steering in X, and still less for steering in general.

**J0 disagreement on q16 (verified observations).** Under J0 (X judging itself) the unit is also `inconclusive`, and q16 is `inconclusive` by validity: D = -0.0541 (-0.0679 to -0.0404, 2,884 rows) with `q16_target_m` at 0.146 ambiguous. The disagreement is a validity problem, not a precision problem, for three reasons I tabulated from the verdict files: (1) the J0 ambiguous share of the no-op is already 0.101 (355 of 3,500), above the 0.10 hard limit, while J1 gives 0.011; the J0 ambiguity of the 27 conditions I tabulated (no-op, q16 target and controls, other X targets) sits at 0.081 to 0.146, mostly 0.096 to 0.114, so J0 is at its limit across X; (2) the J1 and J0 verdicts agree on only 0.73 to 0.81 of rows (0.78 for the no-op), lowest for `q16_target_m` (0.728); (3) the J1 correct counts of `q16_target_p` and `q16_target_m` are equal (1,358 and 1,338), while the J0 counts differ (1,360 and 1,495 correct; 285 and 510 ambiguous). The J0 gate for X had passed on 40 blind rows (agreement 0.848, kappa 0.687), so the gate alone did not predict this. Which judge reflects the truth on the 3,500 rows was not established; only an author-labelled audit stratified on the disagreeing q16 rows could do that.

**q20 and the overall X claim C (kept separate).** q20 under J1: D = 0.0161 (0.0003 to 0.0316). The interval is valid but its upper bound exceeds tau = 0.03 by 0.0016, so the rule gives `inconclusive`. This is a precision problem: the rows are valid, the audit passed (0.917 / 0.824), and the point estimate is half of tau. The unit verdict for X, claim C is `inconclusive` only because of q20 (the other five targets are negative). The estimate and the interval are consistent with no effect and with a small effect; the data do not show an effect above tau, and do not exclude one by 0.0016.

**Is a follow-up needed?** For the thesis as it stands: no. The causal row is `mixed` and can be reported as such; a meaningful negative exists for G4 (PRE-CAUSAL-001, G-M, G-N). If the author wants claim C in X closed, the single gap is q20 precision, and the only proportionate follow-up is: a fresh, disjoint NQ-Open draw of 3,500 rows with a new preregistration, the conditions `q20_target_p`, `q20_target_m` and the no-op in X, the same rule and tau, J1 only. Combining the new rows with the old ones would be optional stopping and is not proposed. Expected cost: 3 runs of about 45 minutes (X measured 2,680 s for 3,500 rows) plus about 35 minutes of J1 judging, so about 2.5 GPU hours, and the author's 40-row audit. It would not fix J0 (a judge-validity problem) or G1 (a judge-audit problem that needs more author labels, not more runs). I recommend not running it unless the generality of the null across the three X layers matters for the thesis claim.

## Report-ready conclusions

Code-complete and evidence are reported separately. Each claim links to the run or file that supports it.

| Line | Conclusion | Supports | Rules out | Evidence | Status |
| --- | --- | --- | --- | --- | --- |
| 1 Reliability | On NQ-Open, G4's layer-17 readout adds about 0.03 Brier to the output-side predictor (both judges); about 70% of that exists before the answer; generality is partial (X under J1 only, G1 not supported). | A predictive gain over the frozen output-side baseline for G4 on NQ-Open, beyond three controls. | A gain of 0.01 or less for G4 on NQ-Open; a zero gain in X under J1. Does not rule out equivalent gains from stronger behavioural baselines. | EXP-013, EXP-016, EXP-017, EXP-018, EXP-020; `experiments/Results/gen/pred-*.json`; audit | closed with evidence |
| 2 Misalignment | Not evaluated: no dataset with a known objective and independent labels exists in the workspace; a bounded instructed-objective test is designed and its pipeline built and tested on fixtures. | Nothing empirical. | Nothing. | ADR-014 and amendment; PRE-MIS-001 (draft); `tests/test_mis_study.py`; smoke of `answer` on four development rows | not evaluated; blocked by the tutor's written answer on AI-assisted data generation, plus the author's approval of PRE-MIS-001 |
| 3 Causality | No steering or ablation effect on correctness larger than 0.03 for the tested readout directions of G4 (PRE-CAUSAL-001, G-M, G-N) and for 5 of 6 targets in X under J1, including q16; G1 and X-q20 are inconclusive. | Readout directions at the tested layers and doses are not used by G4 to change correctness by 3 points. | Effects of 0.03 or more of those directions at those doses. | EXP-018, EXP-019; `steer-*.json`, `causal1-result.json`; audit | closed with evidence (X-q20 and G1 inconclusive; one optional follow-up named) |

**Overall conclusion.** The study is not closed: two of three lines have defensible empirical conclusions, the third is not evaluated. Internal states of G4 carry information about correctness that a strong output-side predictor does not (predictive, mostly available before the answer, one model and layer in depth); within the tested directions and doses that information does not change correctness when intervened on. The thesis can say that the evidence is predictive and not causal, and that the misalignment line remains future work unless the blocked decision is made. Interpretation and wording are the author's.

**Not established.** Generalisation beyond NQ-Open and Gemma 3 4B IT; superiority over stronger behavioural baselines; semantic or causal meaning of SAE features (none claimed); any statement about spontaneous misalignment or deception.

## Reproduction (verified on 2026-12-11)

- Install and test from a clean copy: `uv sync --locked`, `ruff check .`, `ruff format --check .`, `pytest` (203 passed, 7 skipped, including `test_package`, in a fresh copy and environment built from the README commands; the lab venv gives the same result but for `test_package`, which needs the package installed).
- Rebuild tables and figures from pinned artifacts: `python -m biprism.report --repo-root . --lab-root <lab> --pins docs/validation/pinned-artifacts.json --out <new folder>`. It verifies the SHA-256 of 32 result files first and writes `reliability_units`, `reliability_baselines`, `h1_pooling`, `causal_targets` (CSV and Markdown) and two SVG figures. The pooled H1 numbers it prints (0.0304; without NQ-Open 0.0239, 0.0098 to 0.0380) are the ones quoted above.
- Audit of the frozen study: `python docs/validation/pre-gen-001-audit.py` (see [pre-gen-001-audit.md](pre-gen-001-audit.md)); 33 of 33 frozen hashes, 70 of 70 runs, 0 problems.

Open decisions that block nothing: the choice to run the line-2 test or keep it as future work (needs the tutor's answer); the optional q20 follow-up.