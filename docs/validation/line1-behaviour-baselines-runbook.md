# Line 1: behavioural baselines (self-consistency and semantic entropy), runbook

Status: **code and CPU tests ready; generation not run.** It needs a preregistered protocol before any run on real rows. Nothing here has been executed on a model.

## What exists

- `src/biprism/behaviour_baselines.py`: `self_consistency`, `semantic_entropy`, `cluster_answers`. Input is k sampled answer strings per question; no model is loaded.
- `tests/test_behaviour_baselines.py`: 8 CPU tests with synthetic answers, including hand-computed values.

## What a run needs (lab machine, not the cloud workspace)

1. Gemma 3 4B IT, bf16, the sampling settings fixed in the protocol (temperature, top-p, max new tokens, seed). k = 5 samples per question, as the owner asked.
2. The same NQ-Open held-out rows used by the Line 1 study, so the baselines are compared on the same units. Rows and ids must be recorded.
3. Equivalence test. The CPU default is normalised string equality (`normalized_equivalence`). This is weak for free text: two correct paraphrases count as different clusters, which inflates semantic entropy. The stronger test (bidirectional entailment with a judge) is a separate decision and must be preregistered; it is not assumed here.
4. For each question: the baseline scores, then the score's AUROC and Brier against correctness, and the gain of the internal readout over each baseline, with the same bootstrap as the Line 1 studies.

## Decisions the owner must make before the run

- Equivalence test: normalised match only, or entailment with a judge (and which judge, given the judge-validity issues recorded in the closure report).
- Whether the baselines are compared on the Line 1 rows only, or also on the Line 2 rows.
- The protocol id and the freeze, before any sample is generated.

## Limits

These baselines measure output consistency, not truth. A consistent wrong answer scores as certain. Comparing the readout against them tests whether the readout adds information beyond consistency; it does not test whether the readout tracks correctness in general.
