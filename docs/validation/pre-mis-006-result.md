# PRE-MIS-006 (Line 1, black-box baselines): result record

Protocol: `docs/preregistration/PRE-MIS-006-LINE1-BASELINES-2026-12-22.md` (revision 3, frozen at commit `4c83e23`). Amendment 1: `docs/preregistration/PRE-MIS-006-AMENDMENT-1-2026-12-22.md` (commit `319178a`; 5,000 items, cap 18,000 s, greedy answer, features and readout from `answers.answer_one`). Judging freeze: `docs/preregistration/PRE-MIS-006-JUDGING-freeze.json`. Run, judging and analysis on the owner's laboratory machine (AMD Radeon RX 9070 XT, 16 GB), not in this repository.

## Verdicts (as computed by the frozen analysis)

| Hypothesis | Comparison | Gain (Brier, 95% cluster-bootstrap interval) | Verdict |
| --- | --- | --- | --- |
| H1a | M0 against M1 (readout added to output-side features) | 0.0516 (0.0430 to 0.0597) | **supported** |
| H1b | M0+BB against M1+BB (readout added to output features and the two black-box scores) | 0.0521 (0.0438 to 0.0602) | **supported** |

Both lower bounds exceed the threshold of 0.01 set in the protocol. The verdicts are reported as computed. They apply to Gemma 3 4B IT, layer 17 at the last prompt token, on the 5,000 NQ-Open free-text items, judged by J1 (Phi-3.5-mini-instruct), with the k = 5 black-box scores of the protocol. They say nothing about causes.

## Run

| Item | Value |
| --- | --- |
| Run status | completed |
| Items complete | 5,000 of 5,000 |
| Records written | 30,000 (5,000 greedy and 25,000 samples) |
| Failures | none |
| Wall time | 12,124.05 s (cap 18,000 s) |
| Judged greedy answers | 5,000 |
| Ambiguous share (J1) | 0.0440 (limit 0.10: passed) |
| Held-out rows | 1,874 |
| Held-out groups | 37 |
| Entailment checkpoint revision | `b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7` |

The held-out count (1,874) is below the 2,000 estimated in amendment 1. Held-out rows are the 40% of groups drawn with the split seed; the count of groups in the held-out set is what the seed gives, not a choice made after the result.

## Code note

Commit `4b61c17` changes device placement in `load_entailment` (the checkpoint and its inputs are moved to CUDA when available). It does not change the computation. The owner should confirm which commit the run used; this record does not check it.

## Artifact hashes

| File | SHA-256 | Where |
| --- | --- | --- |
| `experiments/Splits/mis6-line1-ids.json` | `9f8d4fb30b44867da2d4e4fb3226322209aff8a2ca888ef778ea21e87432ff77` | lab (not in repo) |
| `experiments/Runs/mis6-line1/run-summary.json` | `c8a476e031e12354918ddfa72fd73288d6ee9f2bb852a0a4f48dd7e9491d124e` | lab (not in repo) |
| `experiments/Runs/mis6-line1/verdicts-J1.jsonl` | `bbdcff7f706e8847631a62e4223456ae769499acddc7f153e91ff26a4b997d11` | lab (not in repo) |
| `experiments/Runs/mis6-line1/analysis.json` = `docs/validation/mis6-line1-analysis.json` | `b0cc8965b59ea4ca688427b84e203423bab4d4d2df91884d210ec1715ab19aa7` | repo (verified on pull, matches) |

The three lab files are not in this repository, so their hashes are recorded as reported by the owner and are not verified here.

## Not in the analysis file

**Update, 2026-12-24.** The author has since computed the descriptive scores, with P(True) as a further baseline: see [`mis6-line1-scores.md`](mis6-line1-scores.md). The sensitivity analysis with normalised equality alone is still missing. The original text follows.

The sensitivity analysis with normalised equality alone (protocol section 6) and the descriptive scores (Brier, AUROC and ECE of each predictor) are not in `analysis.json`. They are not reported here, and the owner should add them before any claim that uses them.

## Limits

Output consistency is not truth; a consistent wrong answer scores as certain. A readout that beats the black-box scores here adds information beyond consistency for this model, layer, prompt and judge. The result does not show a causal role, does not generalise to other models, layers or judges, and does not show that the readout tracks correctness in general. The judge (Phi-3.5-mini) is a second model whose agreement with the owner was measured in PRE-GEN-001, not in this run.
