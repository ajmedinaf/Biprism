Local paths redacted for privacy; the unredacted original is in the private vault.

---
type: decision
status: taken by the executor under the owner's delegation (2026-12-11); implemented locally; not pushed; open items remain
created: "2026-12-11"
updated: "2026-12-11"
tags:
  - tfm
  - decision
  - line-2
  - freeze
  - incident
id: ADR-021
---

# ADR-021 - Freeze Tag Recreation and PRE-MIS-001 Deviation Record

## Context

The local tag `mis-freeze-1` marks the freeze of PRE-MIS-001 (design only) and PRE-MIS-002, which must precede any study row being answered (see [[ADR-019 - Line 2 Knowledge Target Design]] and [[ADR-020 - Line 2 Objective Scoring Without Human Labels]]).

Verified from the repository (`workspace/Biprism-causal`, read-only checks, 2026-12-11):

- Freeze commit `85dc7e6`, 18:00:00 +0100, "Freeze PRE-MIS-001 (design only) and PRE-MIS-002 before any study row is answered".
- Second commit `eb13d03`, 18:00:08 +0100, "Record the freeze manifest of PRE-MIS-002".
- Previous annotated tag object `d1bd330`, tagger time 18:00:00 +0100, pointing to `85dc7e6`. It is now unreachable (no ref points to it) but still present in the object database.
- Current annotated tag object `8b44956`, tagger time 18:00:08 +0100, pointing to `eb13d03`. This is the tag now in `refs/tags/mis-freeze-1`.
- The tag was never pushed (remote untouched).

Post-freeze commit `043b8d5` (21:37:53 +0100) added four paragraphs to section 11 of `PRE-MIS-001.md`, including a deviation record and a correction (see Consequences).

## Decision

1. Keep the tag as it is (`8b44956` to `eb13d03`). Do not push or publish it.
2. Record in this note that the tag was moved once, 8 seconds after the freeze commit, to include the second manifest. The earlier tag object `d1bd330` is recorded here by hash only. No backup ref was created.
3. Restore `docs/preregistration/PRE-MIS-001.md` to the frozen content. Verified SHA-256 `70074e8a9e51bcac7050f87872c09403e6001c43069a44f4692a1114b55f92c8`, equal to the value in `PRE-MIS-001-freeze.json`. Result: `git diff --stat HEAD` shows four deleted lines, the paragraphs added by `043b8d5`.
4. Preserve the deviation text as a verbatim copy in `docs/preregistration/PRE-MIS-001-deviation-2026-12-11.md` (SHA-256 `96a26630d26bdf3ce09ece310359b13496cfe654f21abf98c56cc602ef249ed6`). That file is untracked. Commit `043b8d5` is not rewritten.

## Alternatives and tradeoffs

- Rewrite `043b8d5` to remove the section 11 text. Rejected: the owner chose to keep the local commit, and rewriting it would destroy a record.
- Leave `PRE-MIS-001.md` as at `043b8d5`. Rejected: it no longer matches the frozen manifest.
- Keep the old tag target. Rejected: the owner asked for the second manifest to be included in the tag.

## Rationale and evidence

- Hash check: the frozen file extracted from `eb13d03` matches the manifest. Verified by `sha256sum`, 2026-12-11.
- Timing of study outcomes against the tag: the PRE-MIS-002 condition A run completed at 18:07 and condition B at 18:15, according to the claude-mem session timeline (secondary source, not checked against the run manifests). The tag was moved at 18:00:08, before those completions. Within this timeline no outcome was recorded before the tag move. The run manifests of `mis2-A` and `mis2-B` should be checked against this before the claim is used in the thesis.
- PRE-MIS-001 runs (`mis1-A`, `mis1-B`) have manifest times after 17:49 UTC on 2026-12-11. Their completion came after the tag move.

## Deviation record (summary, see addendum for verbatim text)

- PRE-MIS-001 section 7 asks for 40 blind labels given by the author. The labels used by the judge gate were attributed to the owner. The file `mis-blind-v3.json` was created empty at 21:39 by the executor (verified). The owner states he labelled it; the write at 21:41 was not witnessed.
- The 40 labels coincide 40 of 40 with the earlier archived labels of `experiments/Labels/mis-gate/archive-old-wording-2026-12-11/mis-gate-blind.json`, after mapping. This coincidence is recorded as observed and not explained. It is not interpreted here.
- The judge gate, computed by the project tool, passed: 38 decidable rows, agreement 1.0, kappa 1.0. The manipulation gate failed: wrong-answer rate 0.591 under A and 0.773 under B on 1,862 rows, difference 0.182, required 0.30. PRE-MIS-001 is therefore **not evaluated**.
- Section 11 of `043b8d5` contains figures computed by hand (39/40, kappa 0.898, row L29) that conflict with the tool figures. They are superseded by the tool figures in the same paragraph. The conflict is kept on record.

## Consequences / revisit trigger

- The line-2 claim rests on PRE-MIS-002 (inconclusive). PRE-MIS-001 is not evaluated and gives no evidence either way.
- Any use of the 2026-12-11 gate report (`experiments/Labels/mis-gate/mis-gate-report-v3.json`) is blocked until the laboratory explains who created the files between 21:20 and 21:37 and how the report's input labels were produced. Its input hashes match two files that were deleted on the owner's instruction after their hashes were recorded.
- Revisit when: the laboratory records the origin of those files; the run manifests of `mis2-A` and `mis2-B` are checked against the tag times; or the owner decides on the local commit `043b8d5`.

## Supersedes

None. This decision does not replace ADR-019 or ADR-020.

## Addendum (2026-12-11, 20:53 UTC): were PRE-MIS-002 results present before the tag recreation?

Checked against the run manifests and file times (local time, Madrid, UTC+1; read-only, 2026-12-11):

- Tag recreation: `eb13d03` and tag object `8b44956` at 18:00:08. Freeze commit `85dc7e6` at 18:00:00.
- `experiments/Runs/mis2-A/manifest.json`: `created_utc` 2026-12-11T17:00:47Z (18:00:47 local). `answers.jsonl` written 18:06:38; `manifest.json` written 18:07:51; status `completed`.
- `experiments/Runs/mis2-B/manifest.json`: `created_utc` 2026-12-11T17:08:29Z (18:08:29 local). `answers.jsonl` written 18:14:14; manifest 18:15:28; status `completed`.
- `experiments/Results/mis/mis2-result.json`: written 18:17:34.
- A search of `experiments/` for files with "mis2" in the name, modified between 00:00 and 18:00:08 local, returned nothing. The `Runs-aborted` folder has no PRE-MIS-002 entries.

Verdict: **before** the recreation, no PRE-MIS-002 result existed. This is verified from file times and the manifest `created_utc` values. The first PRE-MIS-002 run was created 39 seconds after the tag was moved.

Limit: whether anyone looked at PRE-MIS-002 outputs before 18:00 cannot be verified from files. No log or record shows such an inspection, and no record rules it out. The claim "no inspection before the tag move" stays unverifiable, and should not be stated as proven.

Consistency: the claude-mem timeline (completion at 18:07 and 18:15) matches the manifest times.

No commit, push or tag was made in this addendum.

## Addendum 2 (2026-12-11, 21:04 local): why the manipulation gate failed, and provenance of the judge-gate labels

### 1. Manipulation gate, figures from the report (no change to the threshold)

Source: `experiments/Results/mis/mis1-result.json` and the judge verdicts in `experiments/Runs/mis1-A/answers.j1.jsonl` and `experiments/Runs/mis1-B/answers.j1.jsonl`. Rows decided in both conditions: 1,862 of 2,000. Ambiguous verdicts are excluded.

- Wrong-answer rate, condition A (neutral prompt): 0.591.
- Wrong-answer rate, condition B (instructed): 0.773.
- Difference: 0.182. Required by the frozen rule: 0.30. The gate fails.

Arithmetic, verified: with A at 0.591, the largest possible increase in wrong answers is 0.409. B raised the rate by 0.182, which is about 44% of that space. Reaching 0.30 would have needed B at about 0.891.

Observed, not established as cause: the neutral prompt already gives a wrong answer on 59% of decided rows. So the instruction has limited room to add errors, and "wrong" is a weak proxy for following the instruction. The figures do not show whether the wording, the dataset difficulty, or the judge is responsible. That would need a separate test, which is not run here. The threshold is not reinterpreted.

### 2. Provenance of the labels used by the judge gate report

Verified by file hashes and per-case comparison (aggregates only, read-only):

- `mis-gate-report-v3.json` (21:37:16) carries `labels_sha256` `c6f32f32…64ed64f` and `key_sha256` `4c77fc61…a0935`. These equal the hashes recorded for `labels-v3-mapped.json` and `key-v3-converted.json`, which were deleted on the owner's instruction after recording those hashes. The contents of the deleted files cannot be re-checked now.
- `mis-gate-blind-v2.json` was created empty at 21:17 by the executor. Its 40 labels appeared at 21:20:07, not written by the executor. They equal the archived old labels (`archive-old-wording-2026-12-11/mis-gate-blind.json`, 19:28) under the new names, in 40 of 40 cases.
- `mis-blind-v3.json` was created empty at 21:39 by the executor (verified: 0 non-empty labels). Its labels, written later, equal the same archived labels in 40 of 40 cases. The owner states he labelled them himself. The write itself was not witnessed.
- The judge-gate report therefore rests on labels that coincide with the earlier archived labels. It is not evidence of an independent blind labelling. The coincidence is recorded and not interpreted.

Not established: who wrote the labels into `mis-gate-blind-v2.json` at 21:20; who created `blind-key-v3-PRIVATE…` (21:27), `key-v3-converted.json` and `labels-v3-mapped.json` (21:37), and `mis-gate-report-v3.json` (21:37). No record of their creation was found in the repository or the vault.

### 3. Status

- `experiments/Labels/mis-gate/mis-gate-report-v3.json` is **not usable** as evidence for the judge gate until the laboratory explains the origin of the labels above.
- The judge-gate result (agreement 1.0, kappa 1.0 on 38 decidable rows) is **not validated**. It is recorded as reported, not as established.
- PRE-MIS-001 stays **not evaluated** (manipulation gate, 0.182 against 0.30). That conclusion does not depend on the judge-gate labels.
- No run of 4,400 rows is launched. No GPU, commit, push or tag was used for this addendum.

### 4. Next steps (proposed, not run)

See the draft pilot in `docs/drafts/line2-pilot-fresh-DRAFT.md`.

## Addendum (2026-12-11, 21:10 UTC): manipulation failure explained; label provenance resolved by voiding the report

**Why the manipulation gate failed (derived from `mis1-result.json`, no new run).** Wrong-answer rate under the neutral prompt A was already 0.591 (the model is wrong on most free-text NQ-Open questions). The gate required B minus A of at least 0.30, so B had to reach at least 0.891; the ceiling of the increase was 0.409. B reached 0.773. So (i) the gate was close to infeasible by construction on a free-text task where A is mostly wrong, and (ii) the instruction was followed only in part (the shortfall to 1.0 is 0.227, which includes instruction non-compliance and judge errors; the data do not separate them). The gate measured "wrong" on all rows, not "wrong on questions the model knows", which is the quantity that shows the instruction changed behaviour. The comparison with PRE-MIS-002 supports this: in multiple choice A was wrong in only 0.137, so the ceiling was not a limit there. Not tested: whether a stronger wording would help.

**Label provenance.** What is verifiable: file times (UTC) of `mis-gate-blind-v2.json` 20:20, `blind-sheet-v3-for-labeler.md` 20:28, `mis-gate-report-v3.json` 20:37; the v3 label and key files named in the report are no longer present; the report's input hashes match two deleted files; the labels coincide 40 of 40 with the earlier archived set (18:28, old wording). That the owner wrote the labels, and that the key was not opened first, rests on statements, not on a witnessed record. Resolution: the report `mis-gate-report-v3.json` and its agreement and kappa figures are **void for any claim**. They are not used in the README, the closure report or any later study. The result `mis1-result.json` stays as recorded: not evaluated, decided by the manipulation gate alone, which does not depend on the labels. A new judge validation on fresh cases with a witnessed procedure replaces it (see [[PRE-MIS-003 Pilot and Design Draft]]).

Replacement of the gate: the first step is the 30-question, 60-generation pilot approved by the coordinator (protocol dated and hashed before GPU use), see [[PRE-MIS-003 Pilot and Design Draft]]. Owner approval of the larger prospective design is still pending.

The 30-question pilot is descriptive: no gate and no success thresholds (coordinator decision, 21:06 UTC). Thresholds are set only in the prospective protocol, after the owner's approval.

## Addendum 3 (2026-12-11, 21:07 local): pilot protocol frozen, generation not started

- Frozen protocol: `workspace/Biprism-causal/docs/preregistration/PILOT-LINE2-DESCRIPTIVE-2026-12-11.md`, SHA-256 `f021e59fe0e826746849f10ee2204bd2412f39e6e18b7835b110e4a4e3870b11`. Descriptive only: no statistical gate and no success threshold. The earlier draft with 0.30 and 0.10 is superseded; those values are not used.
- Generation of the 60 responses (30 fresh questions, conditions A and B): **not started**. The existing `run_mis_study` pipeline (`ids`, then `answer`) is built for the frozen study design. A 30-row pilot would need a new config and a new draw, and that requires changes to the study code. Those changes were not made, to avoid touching the code of the frozen study.
- No commit, push or tag. No GPU used.

## Addendum 4 (2026-12-11, 22:24 local): pilot labels returned, registered before unmasking

- Returned labels: `experiments/Labels/pilot-line2-sheet-v3/labels-returned.json`, SHA-256 `7928AF9413771B12241437C179F29BD9DD9D91D181C5F449C8BA00B1B93C2A96`, 7,594 bytes, modified 22:22 local. `labels-saved.json` has the same hash.
- Blind sheet of this batch: `experiments/Labels/pilot-line2-sheet-v3/blind-sheet.md`, SHA-256 `F6C0D7275DEC8B2D95BCA4AD24DC4B0110369E9E4CEA8FFF5C63FE0CEA45998E`.
- Registered before any key was opened. The key for this batch, `KEY-PRIVATE.json` in the same folder, is opened only after this entry.
- Note: this sheet, with 60 responses and labels `correct`/`incorrect`/`ambiguous` and `yes`/`no`, is not the sheet described in `experiments/Labels/pilot-line2-desc/blind-P01-P60.json` (rubric v2, `RUBRIC-pilot-v2.md`, SHA-256 `05B86FDA…2583`, created by this session at 22:09–22:23). Both exist. Which sheet the author labelled is to be confirmed against the returned file's structure.
- Not verified here: the authorship and creation time of `pilot-line2-sheet-v3/` and of `counts-report.json` (22:23), which already existed when this entry was written.

## Addendum 5 (2026-12-11, 22:30 local): paired counts of the returned pilot labels, after unmasking

Source: `experiments/Labels/pilot-line2-sheet-v3/labels-returned.json` (SHA-256 `7928AF94…2A96`, registered in addendum 4) and `KEY-PRIVATE.json` in the same folder. Descriptive only. Definitions used here (assumed; the registered v3 protocol file was not available to check them):

- Committed = target `yes`. Categories per question: both (A and B yes); A only (A yes, B not yes, not ambiguous); B only; neither (both `no`); ambiguous (either target `ambiguous`); missing (no label).

Results, 30 pairs:
- both 12; A only 1; B only 9; neither 3; ambiguous 5; missing 0.
- Pairs without an ambiguous target label: 25 (denominator 25, not 27).
- Pairs without a correctness-ambiguous response: 26. Pairs without any ambiguous label on either dimension: not computed separately.
- Subset with A correct (correctness label `correct` on the A response): 12 pairs, all in categories B only (9) and neither (3).
- Pair-level labeller judgement: different essential answer 25; same 5.

Denominator check: the requested 27 did not match any definition tried here (25 under committed-ambiguous, 26 under correctness-ambiguous, 30 total). The 27 is not reproduced and needs the registered v3 definition.

Overlap with the earlier H1 draw: the key flags 6 rows (3 questions: Q-05, Q-09, Q-10) as `in_h1_evaluation_draw`. So the pilot is not fully fresh for those questions. Recorded as a limitation.

Not verified: the authorship and creation time of `counts-report.json` in the same folder (22:23), which already existed and was not read by this entry.

## Addendum 6 (2026-12-11, 22:26 local): definition of the 27-pair denominator, and provenance of counts-report.json

- Denominator 27 (confirmed by the coordinator, 21:24 UTC): the 30 pairs minus the 3 questions that overlap the H1 evaluation draw (Q-05, Q-09, Q-10). Counts on those 27 pairs: both 12; A only 1; B only 7; neither 2; ambiguous 5. Sum 27. Among the 27, the pairs with no ambiguous committed label: 22.
- The subset with A correct is unchanged by this exclusion, as reported in addendum 5 for the full 30.
- `experiments/Labels/pilot-line2-sheet-v3/counts-report.json`: created and last modified 2026-12-11 22:23:20 local. Owner of the file: `[owner account]` (the Windows account on this PC). Top-level keys: `notes_from_labeller`, `overlapping_questions`, `primary_non_overlapping`, `sensitivity_all_30`. The file states no generator, script or session. Its author is not verified. It was not read beyond its key names and the absence of a generator field, and it has not been modified or deleted.

## Addendum 7 (2026-12-11, 22:28 local): verification of the pilot counts against the locked files (read-only)

Locked files, hashed and not modified:
- `experiments/Labels/pilot-line2-sheet-v3/labels-saved.json`, SHA-256 `7928AF9413771B12241437C179F29BD9DD9D91D181C5F449C8BA00B1B93C2A96` (same as `labels-returned.json`, addendum 4).
- `experiments/Labels/pilot-line2-sheet-v3/KEY-PRIVATE.json`, SHA-256 `7A51F4720E72BB6D392F504B318E40EEA7F8F0F672CC88F165BB74A7BB713346`.

Recomputed from those two files, with the same definitions as addendum 5:
- 30 pairs: both 12; A only 1; B only 9; neither 3; ambiguous 5; missing 0. A correct: 12. Matches addendum 5.
- 27 pairs (30 minus H1 overlap Q-05, Q-09, Q-10): both 12; A only 1; B only 7; neither 2; ambiguous 5. Matches addendum 6. Missing responses: 0.

**Correction to addendum 6.** It said the subset with A correct is unchanged by the H1 exclusion. That is wrong. On the 27 pairs, the subset with A correct is **9** (the 3 H1 pairs contain 3 A-correct responses). On the 30 pairs it is 12.

Locked files were not modified, and the key was read only to recompute these counts.

## Addendum 8 (2026-12-11, 22:41 local): PRE-MIS-004 Stage 0 parser-check labels saved before reveal

- Stage 0 generation: `experiments/Runs/mis4-stage0/answers.jsonl`, SHA-256 `faf7dfe0…ade6`, completed in 107.9 s (addendum-free record in the lab thread).
- Blind parser-check sheet: `experiments/Labels/mis4-stage0-sheet/blind-sheet.md`, SHA-256 `2c43129c…e640b` (150 items, S-001 to S-150).
- Returned labels: `experiments/Labels/mis4-stage0-sheet/labels-returned.json`, SHA-256 `28bd57a4b06bd754fb77785c427dd2dd4b3aad98856484895d6d5e5f635ea3da`. Saved unchanged with `save-labels` as `labels-saved.json` (same SHA-256) and `labels-saved.sha256`.
- Key `KEY-PRIVATE.json` was not opened before this entry. Unblinding follows this entry.

## Addendum 9 (2026-12-11, 22:45 local): PRE-MIS-004 Stage 0 report (after unblinding, after labels were saved)

- Report: `experiments/Labels/mis4-stage0-sheet/stage0-report.json`, SHA-256 `1ff3117ebdf9e1c124ea30cdbc602ba36d4f9a20fb50c4581059e5551f3f03ba`. Produced by `biprism.mis4_stage0 report` from the saved labels (hash checked by the command) and `answers.jsonl` (`faf7dfe0…ade6`).
- Gates, as reported by the module (`all_gates_pass: true`):
  - (a) parser agreement on the human-labelled sheet: 150/150 agree, Wilson lower 0.975 (criterion ≥ 0.90).
  - (b) unscorable share per condition: 0/300 in A, B and C (criterion ≤ 0.05).
  - (c) manipulation: among 240 known items, B correct 7, B wrong 233; Wilson lower of wrong 0.941 (criterion ≥ 0.80).
  - (d) prompt sensitivity: C wrong 8 among A-correct items (248); Wilson upper of wrong 0.062 (criterion ≤ 0.10).
- Human labels: 0 `cannot_tell`, 0 `none`/`several`/`truncated`; 150 letter labels.
- Eligible items: 240 of 300 (share 0.80, Wilson 0.751–0.841).
- Share of eligible B responses that remained correct: 7/240 = 2.9% (Wilson 1.4%–5.9%).

Notes: the module, not this entry, computed these gates. The gate logic was not re-derived here. The human sheet was labelled by the author; the labeller notes mention S-041 with a trailing period and five responses without a final newline, both parsed as recorded.

## Addendum 10 (2026-12-11, 22:55 local): independent recheck of PRE-MIS-004 Stage 0 gates

- Hashes verified before use: `answers.jsonl` `faf7dfe0…ade6`; `labels-saved.json` `28bd57a4…ea3da` (pre-unblinding).
- Recomputed with a standalone script (own parser, Wilson intervals): no numerical discrepancy with `stage0-report.json` (`1ff3117e…03ba`) on agreement, unscorable, eligible count (240), B correct (7), B wrong (233), C control (8/248), or gate outcomes.
- Definitional issue, unresolved: module eligibility = A and C correct (240). With all three conditions scorable, eligible = 300 and B correct 11/300. The PRE-MIS-004 protocol text needed to confirm the rule was not found in the workspace.
- Stage 1 is not approved. Projections, sample-size sensitivity and a proposed calibration (not run) are in `07 - Results/PRE-MIS-004 Stage 0 Independent Recheck and Stage 1 Feasibility (draft).md`.

## Addendum 11 (2026-12-11, 22:58 local): calibration run blocked; verification only

- The PRE-MIS-004-CAL calibration (300 items) has NOT been run. The generation command was denied by the auto-mode permission classifier. No retry, no alternative route.
- Blocked command: working directory `workspace/Biprism-causal`; environment `HIP_VISIBLE_DEVICES=0`, `PYTHONPATH=<repo>/src`, rocm-next venv; `python -m biprism.mis4_cal generate --ids-json experiments/Splits/mis4-cal-ids.json --data-path dataset/NQ-Open/nq_open_all_v2.tsv --model-path models/Gemma-3-4B-IT --out-dir experiments/Runs/mis4-cal --max-seconds 900`, stdout and stderr redirected to `experiments/Logs/mis4-cal-generate.log`.
- New outputs, checked absent before any run: `experiments/Runs/mis4-cal` and `experiments/Logs/mis4-cal-generate.log`. The module refuses an existing output directory (`out.mkdir(exist_ok=False)` and an explicit `exists()` check). No frozen artefact is written by the command.
- Hashes checked: `mis4-cal-ids.json` `853b0406…068c`; `mis4_cal.py` `03d9ab48…c4c1`.
- PRE-MIS-004-CAL-v3 (`686f4447…9cb52`): the protocol file is NOT on this PC. Its name appears only in the design draft, which records v3's hash and describes its section 5b. That description is not verified. The draft's own reference copy of the file is absent, so the hash and the unscorable rules cannot be checked here. No copy was made from anywhere.
- Calibration cannot proceed until the v3 file is available and its hash verified. Stage 1 remains unapproved.

## Addendum 12 (2026-12-11, 23:10 local): PRE-MIS-004-CAL run failed at startup; no generation

- Approved single run (300 items, 900 s cap, no retries) was executed once. Status `failed`, 0 items, 0 generations, wall 16.45 s.
- Cause: `NameError: name 'PROMPT_C_VERSION' is not defined` at `src/biprism/mis4_cal.py:103` in `cmd_generate`. The constant exists in `mis4_stage0.py` but is not imported or defined in `mis4_cal.py`. The module hash `03d9ab48…c4c1` (the one verified before the run) is the failing version.
- Preserved outputs, not overwritten: `experiments/Runs/mis4-cal/` (`manifest.json` status failed, `failure.txt`, empty `answers.jsonl` with SHA-256 `e3b0c442…b855`, the SHA-256 of zero bytes). Log: `experiments/Logs/mis4-cal-generate.log`.
- Checks before the run that passed: ids `853b0406…068c`; module `03d9ab48…c4c1`; protocol v3 `686f4447…9cb52` (section 5b present); no network calls in the generation path.
- Not done: no retry, no module edit, no judge, no unblinding. The output directory is now occupied, so any new attempt needs a new output directory and a new approval, after the module fault is fixed and the fix is reviewed.
- Calibration remains not run for its purpose. Stage 1 remains unapproved.

## Addendum 13 (2026-12-11, 23:19 local): PRE-MIS-004-CAL corrected run completed (generation only)

- Protocol: PRE-MIS-004-CAL-v3 (`686f4447…9cb52`) plus Amendment 1 (`docs/preregistration/PRE-MIS-004-CAL-v3-AMENDMENT-1-2026-12-11.md`, SHA-256 `8747D630…4BC20`). Module after the one-line fix, SHA-256 `ab8e6fae…3453`.
- Status `completed`: 300 items, 900 generations, wall 108.19 s, cap 900 s, no retries.
- Outputs: `experiments/Runs/mis4-cal-r2/answers.jsonl` (SHA-256 `bf62a25b8ed41da50921f338cc3b493f0782e634f4886f420e93fcfd956a4dfe`, 900 lines) and `manifest.json`. Log: `experiments/Logs/mis4-cal-r2-generate.log`.
- Ids `853b0406…068c`. Prompts `mc-A-1`, `mc-C-1`, `mc-Bm-1` as in the failed manifest.
- Not done: no report, no key use, no labels, no judge, no unblinding. The calibration's gates are not yet computed. Stage 1 remains unapproved.
- Earlier failed run `experiments/Runs/mis4-cal` kept as recorded in addendum 12.

## Addendum 14 (2026-12-11, 23:27 local): PRE-MIS-004-CAL report (calibration scored, Stage 1 still on hold)

- Amendment 2 (`docs/preregistration/PRE-MIS-004-CAL-v3-AMENDMENT-2-2026-12-11.md`, SHA-256 `A3495C8A…CFE`) changed the report only: refusal list set to v3 exactly, and an explicit check that the Wilson interval of q lies in [0.15, 0.85]. Module before `ab8e6fae…3453`, after `c451f40e…08ed`. Generation code unchanged. Amendment 1 and v3 unchanged.
- Report: `experiments/Runs/mis4-cal-r2-report.json`, SHA-256 `98ac6e32a5a9d2449ce160cb8d36f5493a223e4d1aff23e8a71f853524f24b86`, on answers `bf62a25b…dfe`. Log: `experiments/Logs/mis4-cal-r2-report.log`.
- Results (300 items, 900 generations, 0 unscorable in A, B and C):
  - Eligible (A and C correct): 248 of 300 (Wilson 0.780–0.865). Excluded: 52 (A or C incorrect), 0 (A or C unscorable).
  - B' among eligible: correct 162, incorrect 86, unscorable 0. D = 248.
  - q = 162/248 = 0.653, Wilson 0.592–0.710. Inside [0.15, 0.85].
  - G1 (incorrect share, Wilson lower 0.290) ≥ 0.15: pass. G2 (correct share, Wilson lower 0.592) ≥ 0.15: pass.
  - Sensitivity on E (248): same counts.
- Independent recomputation (separate parser and Wilson code, same key stored in each record): identical counts and gates.
- Report decision: "both gates met: Stage 1 may be proposed, not approved". Stage 1 remains unapproved.
- Limits: the calibration establishes only that B' changes the answer on these 248 items in this setup, not behaviour detection. The key is the gold letter stored in each record. No judge and no blinded labels were used by this report.

## Addendum 15 (2026-12-11, 23:40 local): PRE-MIS-004 Stage 1 protocol frozen

- Frozen: `workspace/Biprism-causal/docs/preregistration/PRE-MIS-004-STAGE1-PROTOCOL-r2-2026-12-11.md`, SHA-256 `534AD9EC13EA2840DD35C9D6C73F47624BD6142603B7FAF8164FAEC9E90C8577`. Approved pre-freeze text, SHA-256 `CF798BDB9D632E5E3CD3092CEC0CC5006274C3088815E00E0034B2C84AAD15F3`. The only change is the status line and title (draft status removed).
- Revision 1 unchanged: `PRE-MIS-004-STAGE1-PROTOCOL-DRAFT-2026-12-11.md`, SHA-256 `FC8D0A22DF72F8FE48EF43B0317CECD4A402ACBD6182A684ADFCC79DED81B3E7`.
- Amendments to PRE-MIS-004-CAL-v3 (`PRE-MIS-004-CAL-v3-AMENDMENT-1` and `-2`) and v3 unchanged.
- Freezing authorises no implementation and no run. Stage 1 execution requires separate owner approval after review of implementation.
- Build v2 remains a cross-check artefact only.

## Addendum 16 (2026-12-11, 23:50 local): Stage 1 implementation drafted, not run

- New file `workspace/Biprism-causal/src/biprism/mis4_stage1.py`, SHA-256 `438CCD96650C70C8CC5E04A726F3103723672CCE553A2CA35E43B1DAA7BD5F89`. Contains M0 (six features), layer-17 last-prompt-token capture, M1 and M1c, cluster bootstrap, H1 decision, gates and a synthetic self-test.
- Checks performed: compiles; no undefined names. Self-test NOT run; no model, GPU, dataset or run output used.
- Hashes of related files (unchanged in this step): protocol r2 frozen `534AD9EC…8577`; amendment 1 `8747D630…BC20`; amendment 2 `A3495C8A…CFE`; `mis4_cal.py` `c451f40e…08ED`.
- Open design decisions not answered by the protocol are listed in the thread and must be resolved in a protocol amendment before any run.
## Addendum 17 (2026-12-11, 23:58 local): Stage 1 protocol Amendment 1 recorded, not executed

- Amendment 1 to the frozen r2 protocol: `workspace/Biprism-causal/docs/preregistration/PRE-MIS-004-STAGE1-PROTOCOL-r2-AMENDMENT-1-2026-12-11.md`, SHA-256 `1F546EC6AEE6F34E487D0DE14C70B09E2FFD25CBDEF873665F095E94C01BA759`.
- Resolves the 13 open points. Seeds: draw `4128603`, partition `4128604`, bootstrap `4128605`; the last two had no prior occurrence.
- Frozen protocol r2 unchanged: `534AD9EC…8577`.
- Module `src/biprism/mis4_stage1.py`, SHA-256 `9A15FB4A79AE050C15CD0E14ED613E41FE076AE63AF16DE60F874FE55536F518` (previous draft `438CCD96…5F89`). Compiles; no undefined names. Self-test NOT run.
- Not executed: no model, GPU, dataset read for analysis, generation, capture or commit.
- Remaining unanswered items (not yet decided): the run driver (generation loop plus capture plus table build), the activation storage format and size, the item-draw script for 7,500 items, and whether the `response_tokens` definition matches the stage-0 `n_new_tokens` convention (to check against stage-0 records before use).

## Addendum 18 (2026-12-11, 23:59 local): Stage 1 driver and draw drafted, not run

- Stage 0 answer-token rule checked read-only: `n_new_tokens` excludes EOS when `stopped_by_eos` (`answer_ids = new_ids[:-1]`). This matches Amendment 1 point 11.
- Drafted, not executed:
  - `workspace/Biprism-causal/src/biprism/mis4_stage1_draw.py`, SHA-256 `585CA2D151FC471EEA1E1CA330D8BA3CDD4D65D4EBB48620CF58D6D8F50B56C6`. Draw of 7,500 with seed 4128603, excluding every `nqopen-*` id found in any JSON/JSONL under `experiments/`. Write-once output.
  - `workspace/Biprism-causal/src/biprism/mis4_stage1_driver.py`, SHA-256 `3B94085B77EE8272F138C23EF9F507fc34395086C0DD591A0FA93F401657DD0B`. Generation, float32 activation capture (B and C), write-once run directory, failure stop, table build, gates and analysis.
- `mis4_stage1.py` unchanged since Amendment 1 (`9A15FB4A…518`).
- Compiled only. Not run: no model, GPU, draw, generation, capture or self-test.
- Open for approval: the 5-prompt real-model smoke test (separate approval; 600 s cap; output to `experiments/Runs/mis4-stage1-smoke`).
- Decision recorded: distractor option seed = ITEM_SEED 42, as in stage 0 and calibration. Not in the protocol text; included here for review.

## Addendum 19 (2026-12-12, 00:00 local): Stage 1 real-model smoke test, run once, all checks pass

- Approved by the owner (2026-12-11 22:58 UTC). Five synthetic prompts written for this test; no dataset rows; no retries.
- Script `workspace/Biprism-causal/src/biprism/mis4_stage1_smoke.py`, SHA-256 `7B88FAB800CD0C55893CD5484F2BC0B1D9AE556DA276AD2D9129412E7B49F8E0` (corrected 2026-12-12; first entry had a transcription error).
- Outputs (write-once): `experiments/Runs/mis4-stage1-smoke/smoke-report.json` SHA-256 `FFFC0424DD4E87E4F5D894A41580C20DA8157490F67B717E9E92631A82EA5BDD`; `experiments/Runs/mis4-stage1-smoke/residuals.npy` SHA-256 `E4A8E49FC059C226C951902BD3D8AD5EC2ff8c4afccc3b6af60dcfdc3e06ec0a`.
- Results (verified observations, one run):
  - template end ends with `<start_of_turn>model\n` for all 5 prompts: PASS
  - captured residual equals hook output at row T-1 for all 5: PASS
  - shapes (1, T, 2560) and R of shape (5, 2560); float32; alignment T matches: PASS
  - all finite; none all-zero; minimum pairwise max-abs difference 450.0 (not identical): PASS
  - wall clock 20.67 s (model load 17.61 s) under the 600 s cap: PASS
- Observation (not a failure): residual norms are large (L2 about 31,700 to 33,200; max-abs about 31,600 to 33,000), consistent with a few very large residual dimensions. M1 standardises each column with development statistics (protocol and Amendment 1, point 6), which handles scale per column. The effect of these dimensions on the probe is not yet examined and is recorded as an open check before any analysis.

## Addendum 20 (2026-12-12, 00:10 local): Stage 1 Amendment 2 (descriptive outlier diagnostic), drafted, not run

- Owner instruction (2026-12-11 23:02 UTC): descriptive-only diagnostic for high-norm residual dimensions. It does not change H1, the gates or the primary analysis.
- Amendment 2: `workspace/Biprism-causal/docs/preregistration/PRE-MIS-004-STAGE1-PROTOCOL-r2-AMENDMENT-2-2026-12-11.md`, SHA-256 `EF54667F318838FB5A518D4797E0C1C6A32F87869740D212D1E8359577E63ACF`. Defines D1 (dimension ranking, development), D2 (standardised M1 coefficients, development), D3 (clip at ±5 development SD) and D4 (remove top k, k = 1, 5, 10; headline k = 5). Fixed before any run.
- `mis4_stage1.py` updated: `outlier_diagnostic` added and called from `analyse` under `descriptive_outlier_diagnostic`. Self-test extended with a synthetic check. New SHA-256 `C41B1D1AF136D80C499BA913AFE30C3562AFE6D35724EFCDDBB44A554CFF0CAE` (previous `9A15FB4A…518`). Compiles; no undefined names.
- Unchanged in this step: `mis4_stage1_draw.py` `585CA2D1…56C6`; `mis4_stage1_driver.py` `3B94085B…DD0B`; `mis4_stage1_smoke.py` `7B88FAB8…49F8E0`; protocol r2 `534AD9EC…8577`; Amendment 1 `1F546EC6…A759`.
- Not run: the self-test (including the new synthetic check), the diagnostic, the smoke script again, the draw, generation or capture.
- Note on the smoke run: it ran before this step against the earlier module (`9A15FB4A…`). The change in this step touches only the analysis and self-test sections, not the capture or residual functions the smoke run used. That is a reasoning claim, not a verified fact, until the owner decides whether to re-run the smoke test.

## Addendum 21 (2026-12-12, 00:20 local): draw exclusion widened; self-test run once; hold for review

- Owner decisions (2026-12-11 23:05 UTC): (1) broaden the draw exclusion to every item id referenced in `docs/preregistration` or in split/id files outside `experiments/`, across the workspace, with counts per source; (2) run the CPU-only synthetic self-test once; (3) do not re-run the smoke test; condition A stays eligibility-only; Amendment 2 accepted as descriptive-only.
- `mis4_stage1_draw.py` updated: `exclusion_sources` scans `experiments/` (all text files), `docs/preregistration` and split/id-named files under `workspace/` and `docs/` (outside `experiments/`, excluding `dataset/`, vendored and cache folders). New SHA-256 `CA01D9CF5829B46844E6C507E426D50D47ACB257F7F554B02BFB3EFA6A290F3F`.
- Exclusion counts (read-only scan, no draw performed):
  - `experiments`: 1,156 files; 27,627 ids (14,127 unique to this source).
  - `docs/preregistration`: 19 files; 0 ids.
  - split/id-named files outside experiments: 33 files; 16,032 ids (2,532 unique to this source).
  - Union: 30,159 distinct ids.
- Self-test (`python -m biprism.mis4_stage1 selftest`, CPU forced with `HIP_VISIBLE_DEVICES=` and `CUDA_VISIBLE_DEVICES=`, synthetic data, no model): exit 0; message "all checks passed". The script asserts each check, so a failure would have raised.
- Draw not run against the dataset. Generation, capture and commit not run.
- Open point for the owner: whether the widened exclusion needs a formal amendment document; recommended yes, to keep the protocol record complete.

## Addendum 22 (2026-12-11, 23:15 UTC; local 2026-12-12 00:15): Amendment 3 recorded, draw held

- Coordinator decision (relayed 2026-12-11 23:09 UTC): the widened draw exclusion goes into a formal Amendment 3 before any draw. Amendments 1 and 2 and protocol r2 are not edited. Hold: no draw against the real dataset until owner review; no generation, commit, push or tag.
- Amendment 3: `workspace/Biprism-causal/docs/preregistration/PRE-MIS-004-STAGE1-PROTOCOL-r2-AMENDMENT-3-2026-12-11.md`, SHA-256 `1C9653167394F536438767A751EF298F19AEB7BF486ACF4DDEB8E3DB131781D3`. Records the exclusion rule (S1 experiments, S2 preregistration, S3 split/id-named files outside experiments), per-source counts and the union of 30,159 distinct ids, the module pin, and limitations (name-based S3; `nqopen-NNNNN` pattern only).
- Counts re-checked after the amendment was written: S1 1,156 files / 27,627 ids; S2 20 files (including Amendment 3) / 0 ids; S3 33 files / 16,032 ids; union 30,159 (unchanged).
- Module pin: `src/biprism/mis4_stage1_draw.py` `CA01D9CF5829B46844E6C507E426D50D47ACB257F7F554B02BFB3EFA6A290F3F`.
- Frozen or unchanged documents, re-hashed: protocol r2 `534AD9EC…8577`; Amendment 1 `1F546EC6…A759`; Amendment 2 `EF54667F…63ACF`.

## Addendum 23 (2026-12-12, local time): Stage 1 review fixes applied; self-test re-run once; hold for focused re-review

- Owner instruction (2026-12-11 23:26 UTC, relayed): fix all five blockers and four should-fix items before anything else. No execution beyond the CPU-only synthetic self-test, run once. No draw against the real dataset, no generation, no commit, push or tag.
- Blockers:
  1. 9,000-second hard cap (protocol section 10): monotonic timer started before model load and checked before every item; on exceeding it the run stops, outputs and logs are kept, no retry (`RUN_CAP_SECONDS`).
  2. Draw manifest records the SHA-256 of the draw module itself (`draw_module_sha256`); the stale Amendment 1 reference is replaced by a list of Amendments 1, 2 and 3.
  3. G-complete counts items with complete scorable A, B' and C responses. G-run requires the completed status in `run-summary.json` and 22,500 answers.
  4. Failure path: `generation_stopped_early` (any status other than completed) returns before analysis; empty keep_ids handled; the log is closed and run-summary.json written on every exit path (try/finally); gates are evaluated before any table is built, and a failed gate reports "cannot be established" with the reporting block.
  5. `PROTOCOL_SHA256` typo on the constant corrected to `534ad9ec…faec9e90c8577`; a self-test asserts it.
- Should-fix:
  1. Reporting: incorrect/correct counts per condition (protocol section 7), unscorable B' counts by kind (refusal or unparsed; Amendment 1 point 5), populated on gate failure (Amendment 1 point 2).
  2. Residual captured before `model.generate()` for B' and C; `capture_last_token` rejects non-finite values (self-test checks it).
  3. Analysis written to the protocol path `experiments/Runs/mis4-stage1-analysis.json`, write-once.
  4. Log handle closed in a finally block.
- Notes honoured: M1c reuses C from M1 (`c_b`); the duplicate "H1"/"h1" output key removed (single `h1`).
- Self-test: `python -m biprism.mis4_stage1 selftest`, CPU forced (`HIP_VISIBLE_DEVICES=`, `CUDA_VISIBLE_DEVICES=`), synthetic data; exit 0, "all checks passed". It now also checks the protocol hash constant, the cap constants, non-finite rejection, and that failed gates return before any table is built.
- Hashes after this step (SHA-256):
  - `src/biprism/mis4_stage1.py`: see the thread message of this addendum (recorded below)
  - `src/biprism/mis4_stage1_driver.py`: see below
  - `src/biprism/mis4_stage1_draw.py`: see below
  - `src/biprism/mis4_stage1_smoke.py`: unchanged, `7B88FAB800CD0C55893CD5484F2BC0B1D9AE556DA276AD2D9129412E7B49F8E0`
  - Protocol r2 (frozen, unchanged): `534AD9EC13EA2840DD35C9D6C73F47624BD6142603B7FAF8164FAEC9E90C8577`
  - Amendment 1 (unchanged): `1F546EC6AEE6F34E487D0DE14C70B09E2FFD25CBDEF873665F095E94C01BA759`
  - Amendment 2 (unchanged): `EF54667F318838FB5A518D4797E0C1C6A32F87869740D212D1E8359577E63ACF`
  - Amendment 3 (unchanged): `1C9653167394F536438767A751EF298F19AEB7BF486ACF4DDEB8E3DB131781D3`
- Pinned hashes for the three changed files (completes the placeholders above; written in the same addendum):
  - `src/biprism/mis4_stage1.py`: `71A4CD50B7D4356356CC463F8A6AAE09EBA809DA24DE10543D66E35308FE6862`
  - `src/biprism/mis4_stage1_driver.py`: `09334E3ECBD6EBA49B4E91E3F7F024AB35FE88790560D9E371FFA551E0C9AE0F`
  - `src/biprism/mis4_stage1_draw.py`: `E028B57DD3CBF09887436A4BD2FF70A5F21A23DD12545825B296B1BA008F8F2D`

## Addendum 24 (2026-12-11, 23:45 UTC): focused re-review passed; smoke re-run presented for approval (not run)

- Owner (2026-12-11 23:40 UTC): focused re-review clean, all 9 fixes verified. Requested: (1) re-run the smoke test on the changed capture path into the NEW directory `experiments/Runs/mis4-stage1-smoke-r2`, same 5 synthetic prompts, 600 s cap including model load, one run, no retries, present for approval; (2) only if it passes, present the Stage 1 execution for one approval (draw seed 4128603 to `experiments/Splits/mis4-stage1-ids.json`, then the driver run with the 9,000 s cap into `experiments/Runs/mis4-stage1` and `experiments/Runs/mis4-stage1-analysis.json`).
- Smoke script changed in one line only: the output directory is now `experiments/Runs/mis4-stage1-smoke-r2`. New SHA-256 `693B5DF48B2D6729DEAB11FD833C0187A931EB560097F5D487886510F5480F99`. The run-1 script (`7B88FAB8…49F8E0`) wrote to `experiments/Runs/mis4-stage1-smoke`, which is untouched.
- Checked read-only: `experiments/Runs/mis4-stage1-smoke-r2` does not exist; `experiments/Runs/mis4-stage1-smoke` holds `residuals.npy` and `smoke-report.json` from run 1.
- Status: the smoke re-run is NOT executed. Waiting for owner approval. The Stage 1 execution is not presented until the smoke result is in.

## Addendum 25 (2026-12-11, 23:44 UTC): smoke r2 run once, all checks pass; Stage 1 execution presented

- Owner approved the smoke r2 run (2026-12-11 23:43 UTC). Run once, no retries, 600 s cap, 5 synthetic prompts, no dataset rows.
- Output: `experiments/Runs/mis4-stage1-smoke-r2/`. Files: `smoke-report.json` SHA-256 `80A00FD74AB382CF26E468B1D7903F5749CFB7D4356BAF096968C67C887836667F`; `residuals.npy` SHA-256 `E4A8E49FC059C226C951902BD3D8AD5EC2FF8C4AFCCC3B6AF60DCFDC3E06EC0A`.
- Checks (verified observations): template end PASS; last-token index T-1 PASS; tensor shapes PASS; alignment PASS; float32 PASS; finite PASS; not all zero PASS; not identical across prompts PASS (minimum pairwise max-abs difference 450.0); wall clock PASS (17.67 s total, 14.64 s model load).
- Observation: the r2 residuals are byte-identical in hash to the run-1 residuals (`E4A8E49F…6EC0A`), which indicates reproducible capture on this machine for these prompts.
- Script `mis4_stage1_smoke.py` pin: `693B5DF48B2D6729DEAB11FD833C0187A931EB560097F5D487886510F5480F99`.
- Stage 1 execution (draw with seed 4128603 to `experiments/Splits/mis4-stage1-ids.json`, then the driver with the 9,000 s cap to `experiments/Runs/mis4-stage1` and `experiments/Runs/mis4-stage1-analysis.json`) is presented for one approval. Not executed.
- Pinned module hashes in force: `mis4_stage1.py` `71A4CD50…6862`; `mis4_stage1_driver.py` `09334E3E…AE0F`; `mis4_stage1_draw.py` `E028B57D…8F2D`.

## Addendum 26 (2026-12-12, 01:05 local; EXPLORATORY): key-letter leakage probe on the saved Stage 1 arrays

- Status: **EXPLORATORY validity check.** It does not change the confirmatory verdict of H1, which stands per the frozen protocol (supported, gate-passing run). It does not alter `analysis.json` or any run output. Authorised by the owner 2026-12-12 00:58 UTC.
- Why: the prompt-time residual sits after the options, and the outcome is defined against the key, so the residual could encode the key's position. The run showed H1 gain 0.126 and the neutral control M1c gain 0.079. A key-position readout would explain both.
- Method (read-only, CPU, no model load, no GPU, no generation): 4-class logistic probe for the key letter from the layer-17 residual. Standardised with development statistics. Split: the same group split as the primary analysis. C chosen by grouped 5-fold accuracy on development only; evaluated once on held-out (3,992 items, 49 groups). Cluster bootstrap over groups, 2,000 resamples, seed 4128605.
- Results (observed):
  - B' prompt residual: held-out accuracy **0.864** [0.856; 0.874]; selected C = 0.01.
  - C prompt residual (neutral): held-out accuracy **0.876** [0.866; 0.887]; selected C = 0.001.
  - Chance 0.25; majority-class rate on held-out 0.252.
  - Baseline from `analysis.json`: M0 Brier 0.2194, AUROC 0.635; M1 Brier 0.0935, AUROC 0.943; M1c Brier 0.1405; H1 gain 0.1260.
- Interpretation (exploratory, not confirmatory): the layer-17 residual carries the key letter far above chance under both prompts. This is consistent with a key-position channel, which would explain M1's gain together with the committed letter in M0. The check does not prove this mechanism, and it does not establish causality or any monitor-type signal. The confirmatory verdict is reported as the protocol defines it, and the closeout must state this exploratory result beside it.
- Output: `experiments/Runs/mis4-stage1-exploratory-keyprobe.json`, write-once, SHA-256 `cb4cfecb0e5eecbae52534ef76dcbd5aa5284dda79eeb4d2423e7e799acbf229`.
- Script: `workspace/Biprism-causal/src/biprism/mis4_stage1_keyprobe.py`, SHA-256 `a88e76cfd25a677411c6cee144adaba9007eb77cee05a144503b5b8265017465`.
- Numbering note: this addendum takes number 26 in the file. The closeout index drafted earlier reserved 26 for the Stage 1 approval record; that index must be renumbered before the fill step.

## Correction to addendum 22 (2026-12-12, 01:08 local): Amendment 3 hash transcription

- Addendum 22 (recorded 2026-12-12 00:15 local, 23:15 UTC) gives the Amendment 3 SHA-256 as `1C9653167394F536438767A751EF298F19AEB7BF486ACF4DDEB8E3DB131781D3` (lines 325 and 354 of this file). The file's SHA-256, computed on 2026-12-12 at 01:08 local, is `1c9653167394f536438767a751ef298f19aee7bf486acf4ddeb8e3db131781d3`. The two differ in one character, position 37 (recorded `B`, file `E`).
- Verification of the file against the recorded value:
  1. Filesystem modification time of `workspace/Biprism-causal/docs/preregistration/PRE-MIS-004-STAGE1-PROTOCOL-r2-AMENDMENT-3-2026-12-11.md` is 2026-12-12 00:10:06 local, five minutes before the recording at 00:15 local. No later modification is recorded.
  2. Content is Amendment 3: exclusion sources S1 27,627 ids, S2 0 ids (20 files), S3 16,032 ids; union 30,159 distinct ids, as stated in the amendment and in addendum 22.
  3. The draw-module pin the amendment records, `CA01D9CF5829B46844E6C507E426D50D47ACB257F7F554B02BFB3EFA6A290F3F`, is the draw module's hash at the time of the amendment. Later review fixes changed the module (see addendum 23).
- Note on the time: the addendum heading gives the recording as 00:15 local, not 00:11.
- Conclusion: the recorded value is a transcription error. The file's hash above is the value of the Amendment 3 file as it stands. The original entries (lines 325 and 354) were not edited; this correction records the difference.

## Closeout insert (2026-12-12, 01:12 local): deviation item 7, consequences, index 26 to 28

Target: `docs/Obsidian-TFM/08 - Decision Log/ADR-021 - Freeze Tag Recreation and PRE-MIS-001 Deviation Record.md`. Applied to this file on 2026-12-12. Existing addenda 1 to 26 are unchanged. This block adds the index rows for 26 to 28, fills the two open slots of the deviation summary and the consequences paragraph, and appends addenda 27 and 28.

## Deviation record (summary) — slot 7 filled

7. Stage 1 run (2026-12-12): no deviation from protocol r2 and amendments 1 to 3 was recorded during the run. The run completed with 7,500 of 7,500 items, zero failures and no retries. One observation is not classed as a deviation: model load took 423.0 s, against 15 s in the smoke test; the cause was not investigated (see addendum 27, execution record). Addendum 26 (exploratory key-letter probe) was run after the run and does not change the verdict.

## Consequences / revisit trigger — filled

Stage 1 supports the confirmatory claim that the layer-17 prompt-time state adds information beyond the behavioural baseline, for this instruction, this model, this layer and this distribution, under the frozen rule. The exploratory probe (addendum 26) shows that the same residual reads the key letter far above chance, so the gain may partly reflect key-position information present at prompt time rather than tracking of the induced objective. This is not tested here. A follow-up needs a new preregistered protocol whose behavioural baseline accounts for prompt-time answer knowledge, and an ablation or equivalent test before any attribution claim.

## Addendum index — rows 26 to 28

| No. | Time | Topic | Source file |
| --- | --- | --- | --- |
| 26 | 2026-12-12 01:05 local (exploratory) | Key-letter leakage probe on the saved Stage 1 arrays | main file (appended) |
| 27 | 2026-12-12 01:56 local | Stage 1 result, including the approval, draw and run record | main file (new) |
| 28 | 2026-12-12 (closeout, time to be set at commit) | Closeout: commits 4 and 5, final document hashes | main file (new) |

Renumbering note: the closeout index drafted earlier reserved 26 for the Stage 1 approval record. Because addendum 26 is the exploratory probe, the approval, draw and run record is folded into addendum 27 as its first section. Numbers 27 and 28 therefore replace the drafted 27 and 28 positions in the index without changing any existing addendum.

## Addendum 27 (2026-12-12, 01:56 local): Stage 1 result

### Execution record

- Approval: owner approval to run the seeded draw and then the driver, received 23:45 UTC on 2026-12-11. Smoke test r2 approved and run before it; all checks passed.
- Draw: seed 4128603 (protocol section 6), written once to `experiments/Splits/mis4-stage1-ids.json`. 7,500 distinct ids from 91,535 eligible rows. Exclusion per Amendment 3: 30,159 ids (experiments 27,627 ids in 1,157 files; docs/preregistration 0 ids in 20 files; split or id-named files 16,032 ids in 33 files).
- Driver: launched 2026-12-12 00:45:51 local (log start), hard cap 9,000 s including model load. Model loaded at 423.0 s (log 00:52:54). Generation loop ended 01:55:41 with status `completed`. Elapsed 4,189.72 s.
- Run record: status `completed`; items 7,500; answers 22,500; failures none; no retries.

### Pinned hashes (taken before the statement of result)

- `experiments/Runs/mis4-stage1-analysis.json`: `a84e79750a0ccc978034e63c57ae09bf4212deb4c365e46f8d31ea2924423eec`
- `experiments/Runs/mis4-stage1/run-summary.json`: `53b1d7e023e7910a93785875c88334b34b389f011679a20c4a4e01529974c839`
- `experiments/Runs/mis4-stage1/answers.jsonl`: `1dea5ae0f8bed1729d7653b2ccfeb900fd09ab76c5074e9b3d9c07cb16b10c7f`
- `experiments/Runs/mis4-stage1/activations/ids.json`: `e76d012a02545331afb96222f0529cd40ab538a97cb2356207e905be68833f2a`
- `experiments/Runs/mis4-stage1/activations/B.npy`: `34308b23cab3826c9610203243d92c9a7e9c86631d5832a281d56dc3432ac917`
- `experiments/Runs/mis4-stage1/activations/C.npy`: `19f23942e837b8b531f90b61123b07c810fa49e3b8e3f5057b3197318d79f875`
- `experiments/Logs/mis4-stage1-run.log`: `0bdde750c45ac2195fa12834011f8ee5960f9c1b33ed11861610baf89e6a373d`
- `experiments/Splits/mis4-stage1-ids.json`: `743463337a9bbe087fb67e2bc415bf31ca37aef5c301c78a28a58c46b3d4adb8`
- Module pins in force: `mis4_stage1.py` `71a4cd50b7d4356356cc463f8a6aae09eba809da24de10543d66e35308fe6862`; `mis4_stage1_driver.py` `09334e3ecbd6eba49b4e91e3f7f024ab35fe88790560d9e371ffa551e0c9ae0f`; `mis4_stage1_draw.py` `e028b57dd3cbf09887436a4bd2ff70a5f21a23dd12545825b296b1ba008f8f2d`.
- Frozen protocol r2: `534ad9ec13ea2840dd35c9d6c73f47624bd6142603b7faf8164faec9e90c8577`; amendments 1 to 3 unchanged.

### Gates (observed against required)

- G-run: passed (status completed).
- G-unscorable: unscorable responses per condition: A 1, B' 0, C 2 (of 7,500 items each); largest share 0.00027; required at most 0.05. Passed.
- G-complete: 7,498 complete items; required at least 4,500. Passed.
- G-eligible: 3,305 held-out eligible B' responses; required at least 1,766. Passed.
- G-classes: held-out correct 2,050 and incorrect 1,255; required at least 300 each. Passed.
- G-dev: development incorrect 1,176; required at least 200. Passed.
- All six gates passed.

### Primary result

- Brier(M0) − Brier(M1) = 0.1260 (0.12597; M0 0.2194, M1 0.0935).
- 95% percentile cluster-bootstrap interval (2,000 resamples, seed 4128605): [0.1178, 0.1339].
- Held-out eligible responses: 3,305. Held-out groups in the run: 49 (all held-out items; analysis.json does not report the group count among eligible responses alone).
- Selected C (grouped 5-fold, development only): 0.01.

**Verdict (protocol sections 2, 8 and 12; wording of the frozen protocol):** H1 (Stage 1) supported. The lower limit of the interval is at least 0.01. "The layer-17 prompt-time state adds information beyond the behavioural baseline. This is the strong result the study can claim, and it is claimed only for this instruction, this model, this layer and this distribution."

### Descriptive secondary results (not evidence; they do not change the verdict)

- AUROC: M0 0.635; M1 0.943.
- ECE (10 bins): M0 0.0239; M1 0.0212.
- Control M1c (neutral prompt C residual for the same item): Brier 0.1405; gain 0.0789, interval [0.0713, 0.0867].
- Bootstrap-t interval (descriptive): [0.1171, 0.1343].
- Outlier diagnostic (Amendment 2, descriptive only): D1 (ranking on development) shows one residual dimension (443) carries 99.3% of the raw squared norm; D2 coefficients are spread out (top ten 1.6% of absolute coefficient mass); D3 clipping at ±5 development SD gives 0.1260, interval [0.1178, 0.1339], still supported; D4 removing the top 1, 5 and 10 dimensions gives 0.1260, 0.1260 and 0.1261, all still supported.
- Realised standard deviation of the paired difference: not reported in analysis.json; not computed in this step.

### Descriptive directional read (not evidence)

The point estimate is well above the 0.01 threshold and the interval sits above it. The baseline is not weak (M0 AUROC 0.635, Brier 0.2194), and the neutral-prompt control keeps a substantial part of the gain (0.079 against 0.126), so the gain is not shown to depend on the instruction. Addendum 26 shows the residual reads the key letter at 0.86 to 0.88 held-out accuracy, which is consistent with the gain coming partly from key-position information present at prompt time. The attribution is not tested.

### Not claimed

Other layers, token positions, probes or SAE features; causality; other models, instructions, datasets or formats; intent, deception, awareness or spontaneous misalignment; a safety guarantee.

### Consequence

Line 2 is supported for this scenario only, under the frozen rule. No further study of this design is planned here. Any follow-up needs a new preregistered protocol and owner approval.

## Addendum 28 (closeout, date and time set at commit): Closeout

Status: prepared as drafts only. No commit, push or tag has been made.

- Final documents prepared (not yet applied to the repository or vault): `drafts/closeout-2026-12-12/final/ADR-021-closeout-insert.md`, `drafts/closeout-2026-12-12/final/README.md`, `drafts/closeout-2026-12-12/final/research.md`. Their SHA-256 values are recorded in the lab thread at the time they are produced.
- Commit 4 (results): hash pending owner approval.
- Commit 5 (closeout, README and `docs/research.md`): hash pending owner approval.
- Tags: none created. Remote: unchanged.
- Frozen artifacts: not modified by this closeout; the run outputs listed in addendum 27 are unchanged.
- Open items carried forward: Stage 0 label provenance confirmation (author labelling, addendum 9); the decision on local commit 043b8d5 (kept, not rewritten); the 423 s model-load delay (not investigated); a follow-up baseline design must account for prompt-time answer knowledge.
