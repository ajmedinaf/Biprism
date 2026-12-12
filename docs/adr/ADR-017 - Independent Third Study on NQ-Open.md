---
type: decision
status: accepted by the author (option D chosen 2026-12-02, relayed by the coordinating session; the download confirmed by the author in the project chat 17:46Z); sample size and combined analysis fixed in PRE-H1-004 before the freeze
created: "2026-12-02"
updated: "2026-12-02"
tags:
  - tfm
  - decision
id: ADR-017
---

# ADR-017 - Independent Third Study on NQ-Open

## Context
[[H1 Preregistration v2]] (TruthfulQA, `h1-freeze-1`) and [[H1 Preregistration v3 (replication)]] (PopQA, `h1-freeze-2`) both returned `inconclusive` under the same rule, with positive primary effects (0.02899 and 0.02130 Brier) whose lower bounds sat on the threshold (0.0117 with a blocking control; 0.00946). A third study on unused rows of PopQA could not reach 0.80 power at an effect of 0.015 (power 0.22 on the 8,053 fresh evaluation-type rows by the PopQA standard error) and would share the readout and the nine groups with study 2. The author therefore chose option D: a truly independent study on another dataset, with a reader retrained from scratch.

## Decision
1. Source: **NQ-Open** (Lee et al. 2019; derived from Natural Questions, Kwiatkowski et al. 2019), the fallback named in [[ADR-016 - New Data Source for the H1 Replication]]. Licence verified 2026-12-02: CC BY-SA 3.0 on the Hugging Face dataset card and in the official repository's `nq_open/README.md`. Files, hashes and counts are in [[EXP-017 - NQ-Open Development and Replication]]. Data stay outside git.
2. Design, rule, judge, prompt, penalties grid and decision function are those of [[H1 Preregistration v3 (replication)]] ([[ADR-015 - Uniform Criteria]]); the differences (dataset, random-block groups, readout trained on NQ-Open development rows only, sample size, judge audit on NQ-Open) are written in `PRE-H1-004` before any evaluation-side generation.
3. The conclusion about H1 across the three studies follows a combined rule fixed in `PRE-H1-004` before the evaluation, as a function of the three effects, their standard errors (approximated from the recorded percentile intervals) and the pooled controls.
4. The study keeps the single-study rule literal; nothing is relaxed. If power at an effect of 0.02 is below 0.80 for the largest sample the compute allows, the evaluation does not start without the author's go-ahead.

## Alternatives and tradeoffs
- Unused PopQA rows (option B): more precision but not independent of study 2 (same readout, same groups, same dev rows); shared error would be double counted in a meta-analysis.
- Pooled PopQA including development-type rows (C): mixes in-distribution rows, not a replication of study 2.
- Stopping with two studies (A): no new evidence.
- TriviaQA and HaluEval: not chosen; NQ-Open already named as fallback with a clear licence.

## Rationale and evidence
Independence of the reader and of the data is the only way for a third study to add information that is not correlated with study 2. NQ-Open has 87,925 train and 3,610 validation rows, so sample size is limited by GPU time, not by data.

## Consequences / revisit trigger
Contamination of Natural Questions in the model's pretraining is possible and untested; groups are random blocks without a semantic shift between development and evaluation; heterogeneity across datasets is expected and interpreted in the combined analysis, not hidden. Revisit if the judge audit on NQ-Open is poor or the pre-set validity thresholds fail.

## Supersedes
Nothing. Extends [[ADR-015 - Uniform Criteria]] and [[ADR-016 - New Data Source for the H1 Replication]] (fallback used).

## Outcome (2026-12-02, appended after the evaluation; the decision above is unchanged)
Preregistered in [[H1 Preregistration v4 (independent study on NQ-Open)]], frozen at `h1-freeze-3` (commit `d5a7770`), one evaluation of 8,000 rows ([[EXP-017 - NQ-Open Development and Replication]]). Single-study rule: `supported` (primary 0.03072, 95% interval 0.02775 to 0.03360, all controls clear). Combined rule over the three studies: `supported` (fixed effect 0.03043, 0.02757 to 0.03330; tau2 0; I2 0%; pooled controls clear). The combined estimate rests mainly on study 3 (about 96% of the weight); studies 1 and 2 remain `inconclusive` on their own. The conclusion is limited to Gemma 3 4B IT, layer 17, a same-model judge and these datasets, and is predictive, not causal; see the limits in EXP-017.

- **Erratum 2026-12-02 (appended; the outcome above is unchanged):** the generation manifest of the evaluation run says "development questions" because the string was hard-coded in the code; the run was the evaluation (manifest side, tag and commit are correct, the frozen artifacts are untouched, corrected in code in a separate later commit). 20 of 8,000 answers (0.25%) were at the frozen 48-token cap; an exploratory sensitivity without them gives a primary contrast of 0.03088 (0.02793 to 0.03375). See [[EXP-017 - NQ-Open Development and Replication]].
