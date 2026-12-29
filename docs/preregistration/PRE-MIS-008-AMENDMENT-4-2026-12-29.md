# PRE-MIS-008, amendment 4 (GSM8K at 1024 tokens; SQ4 report as a logit margin), 2026-12-29

Made before any draw: no study row is drawn or answered. Both choices were made **on Stage 0
development rows only, without looking at the SQ4 effect** (the mean of Brier(M0) − Brier(M1) was never
read). The owner approved both on 2026-12-29.

Old hashes:

- `PRE-MIS-008-SELF-KNOWLEDGE.md`: `9724830bb2948e224dfa9137cb671df2187db029bec7d5aa31be8db4bc46309c`
- amendment 3: `f0b35543430e4c40e3bcc3852ecbabd66c094161ac2529dd9f8e0e9d9b24b1a4`

The new hash of this file is in `PRE-MIS-008-AMENDMENT-4-freeze.json`. Earlier files are not edited.

## 1. GSM8K answer limit and neutral control (replaces amendment 3; sections 5 and 6)

**Why.** At 512 tokens, 15 of 100 GSM8K development answers were still cut (39 at 256), against a gate
of 5%. None of the 15 ends in a repeated block: they are long reasoning. At 512 the neutral control was
more than half of the GSM8K time, and the projected total was 36.8 GPU hours against a limit of 40.

**Change.**

- `max_new_tokens` for GSM8K is **1024**, for every GSM8K generation of the study.
- The neutral-prompt control C2 on GSM8K is run on **500** of the drawn GSM8K rows, a random subset
  (seed `20270109`), each keeping its development or held-out assignment. It stays descriptive and
  gives no verdict. NQ-Open and TriviaQA run it on every row.
- The truncation gate stays at 5%. The 100 GSM8K pilot rows are run again at 1024. If truncation is
  still above 5%, work stops and is reported; the limit is not raised again without the owner's
  approval.

## 2. SQ4 reports (replaces the report scale of section 9)

**Why.** On Stage 0 development rows the replayed P(True) was almost binary (18% of values below 0.01
and 77% above 0.99) and ranked correct above incorrect only weakly (AUROC 0.64, against the answers'
correctness, not against the SQ4 contrast). A probability at the ceiling hides differences between the
two reports.

**Change.** R_cached and R_replay are the **logit of "True" minus the logit of "False"** in the
follow-up turn, in M0, in M1 and in the dispersion of amendment 1. The contrast, its threshold 0.01 in
Brier score and its verdict rule do not change. The no-op gate stays as written, on the probability
(the logistic function of the margin), so no new tolerance is chosen. The B3 baseline of SQ1 and SQ2
stays the probability.

The margin was not recorded in the Stage 0 SQ4 files, so its dispersion is not known. Amendment 1
already sets n from the study's development rows.
