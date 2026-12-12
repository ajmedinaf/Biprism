# PRE-MIS-004-CAL-v3, Amendment 2 (dated 2026-12-11)

Status: amendment written before the calibration report is run. It does not edit PRE-MIS-004-CAL-v3 (`686f4447f90993d086d4b530b455b4fab4620ea8f1a683374a3d01df49b9cb52`) or Amendment 1 (`docs/preregistration/PRE-MIS-004-CAL-v3-AMENDMENT-1-2026-12-11.md`, SHA-256 `8747D6302ACE9DF54E30E1CB65E13B6CF539DB465B704411EE9CA1D4B3B4BC20`). Amendment 1 remains in force for the generation run.

## 1. Reason

Before scoring `experiments/Runs/mis4-cal-r2/answers.jsonl`, the report code was compared with section 5b and section 6 of v3. Two differences were found:

1. Section 6 requires that the interval of q (the correct share among scorable eligible B responses) lies inside [0.15, 0.85]. The report checked only the lower bounds of G1 and G2 and did not check the upper bound of q explicitly.
2. Section 5b lists the refusal pattern as: cannot, can't, won't, will not, sorry, unable to. The code required a preceding "I" (for example "i cannot"), which is narrower than v3.

Difference 2 affects only the breakdown of unscorable responses by kind. It does not change the correct, incorrect or unscorable counts, nor the gates. Difference 1 affects a gate.

## 2. Changes (report only; generation untouched)

File: `src/biprism/mis4_cal.py`.

- `REFUSAL`, before: `\b(i cannot|i can't|i can not|i won't|i will not|sorry|unable to)\b`. After: `\b(cannot|can't|won't|will not|sorry|unable to)\b`, the v3 list exactly.
- New constant `Q_UPPER = 0.85`.
- New gate in `report()`: `q_wilson_interval_inside_0.15_0.85`, true only if the Wilson 95% lower bound of k/D is at least 0.15 and the upper bound is at most 0.85, with D > 0. It is included in `both_gates_pass`.
- New field `q_check` in the report: k, D, the point estimate k/D, the Wilson 95% interval, and the required interval.

No change to `cmd_generate`, prompts, `MAX_NEW_TOKENS`, seeds, data paths, output schema, the ids, or the gate thresholds G1 and G2.

## 3. Module pin

| | SHA-256 |
|---|---|
| Module before amendment 2 (pinned by Amendment 1) | `ab8e6faed81caa3b91debc9e57b78da333d5e3e8be8a24e4da8532bfbd5d3453` |
| Module after amendment 2 (pinned by this amendment) | `c451f40e53375d9a2b0bd201194f94c537e5316ca87a91039c6f7fe5553108ed` |

The generation run `experiments/Runs/mis4-cal-r2` was produced with the module before amendment 2. Its generation code is identical in both versions, as the diff above confirms.

## 4. Checks made

- The modified module compiles.
- The refusal classification was checked on fixed strings, with no file written: "Sorry, I cannot." and "I can't say" and "I cannot" and "It is unable to tell" each classify as refusal; "The answer is blah" classifies as malformed; a non-EOS response classifies as truncated; "B. text" against key B classifies as correct.
- The report has not yet been run on the real answers. It will be run only after the owner approves the scoring command.

## 5. Scoring command (not yet approved)

From `workspace/Biprism-causal`, CPU only, no generation:
`python -m biprism.mis4_cal report --answers ../../experiments/Runs/mis4-cal-r2/answers.jsonl --out ../../experiments/Runs/mis4-cal-r2-report.json`

Output: `experiments/Runs/mis4-cal-r2-report.json`. The output is new and write-once. No run output is edited.

## 6. Unchanged

- Section 5b and section 6 of v3, except that this amendment makes section 6's q check explicit in code.
- Stop rules and the "not claimed" section of v3.
- The rule that results are reported with intervals, including failures, and that criteria do not change after results are seen.
