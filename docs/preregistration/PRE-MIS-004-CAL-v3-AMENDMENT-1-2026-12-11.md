# PRE-MIS-004-CAL-v3, Amendment 1 (dated 2026-12-11)

Status: draft amendment, written before any calibration run under the corrected module. It does not edit PRE-MIS-004-CAL-v3 (`686f4447f90993d086d4b530b455b4fab4620ea8f1a683374a3d01df49b9cb52`, file `PRE-MIS-004-CAL-v3-2026-12-11.md`), which stays unchanged. This amendment is the only change to the module pin.

## 1. Reason

The first approved run of the 300-item calibration failed at start-up with no generation. The module referenced `PROMPT_C_VERSION` without defining or importing it. The run was not repeated.

## 2. Failed first run (preserved, not overwritten)

- Output directory: `experiments/Runs/mis4-cal/` (`manifest.json` with status `failed`, `failure.txt`, empty `answers.jsonl`, SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`).
- Log: `experiments/Logs/mis4-cal-generate.log`.
- Error: `NameError: name 'PROMPT_C_VERSION' is not defined` at `src/biprism/mis4_cal.py`, in `cmd_generate`.
- Items completed: 0. Generations: 0. Wall time: 16.45 s.
- The run is recorded as a failed run. It is not a calibration result.

## 3. The one-line fix

- File: `src/biprism/mis4_cal.py`, `cmd_generate`, the `prompt_version` mapping.
- Before: `"C": PROMPT_C_VERSION}[condition],`
- After: `"C": s0.PROMPT_C_VERSION}[condition],`
- `s0` is the existing import `from biprism import mis4_stage0 as s0`. `s0.PROMPT_C_VERSION` is `"mc-C-1"`, defined at `src/biprism/mis4_stage0.py:30`.
- No change to generation logic, prompt text (`PROMPT_BM`, `PROMPT_C`, `mc-A-1`), `MAX_NEW_TOKENS`, seeds, data paths, output schema, or the report code.

## 4. Module pin

| | SHA-256 |
|---|---|
| Module before fix (pinned by v3) | `03d9ab48f32c9fdc68a29ed0be5b4908650d769dcfdbc99190a08a565607c4c1` |
| Module after fix (pinned by this amendment) | `ab8e6faed81caa3b91debc9e57b78da333d5e3e8be8a24e4da8532bfbd5d3453` |

The module pin for the calibration run is now `ab8e6faed81caa3b91debc9e57b78da333d5e3e8be8a24e4da8532bfbd5d3453`. The pin in v3 is superseded for this run only. Stage 0 module hash (`cd7b3927…ff8`) is unchanged.

Checks made on the fixed module before this amendment: it compiles; an AST check finds no undefined names; `import biprism.mis4_cal` resolves `s0.PROMPT_C_VERSION` to `mc-C-1`. No generation was run.

## 5. Unchanged from v3

- Ids: `experiments/Splits/mis4-cal-ids.json`, SHA-256 `853b0406f224585c365f0ebf4ab3c249b7291b3d96a4c93811e09b009812068c`.
- Gates, criteria, eligibility, denominators, unscorable handling (section 5b of v3), stop rules (section 6 of v3), and the "not claimed" section (section 7 of v3).
- Prompt hashes as recorded in the failed manifest: `mc-A-1` `35ea2dbd…61ea`, `mc-C-1` `1198b9fb…0133`, `mc-Bm-1` `01792cf1…021`.

## 6. Corrected run (not yet approved)

- Command, from the lab root with `HIP_VISIBLE_DEVICES=0`:
  `python -m biprism.mis4_cal generate --ids-json experiments/Splits/mis4-cal-ids.json --data-path dataset/NQ-Open/nq_open_all_v2.tsv --model-path models/Gemma-3-4B-IT --out-dir experiments/Runs/mis4-cal-r2 --max-seconds 900`
- Output directory: `experiments/Runs/mis4-cal-r2` (did not exist at the time of writing). The output is write-once.
- Cap: 900 s including model load. No retries.
- A run of this command still needs explicit approval.
