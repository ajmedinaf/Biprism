# PRE-MIS-008, amendment 3 (GSM8K answer limit), 2026-12-29

Made before any draw: no study row is drawn or answered. It is made **after** the Stage 0 pilot, on
development rows, and only its truncation rate motivates it.

Amended text: `PRE-MIS-008-SELF-KNOWLEDGE.md` (SHA-256 `9724830bb2948e224dfa9137cb671df2187db029bec7d5aa31be8db4bc46309c`), section 5. It and amendments 1 and 2 are not edited.

## Finding

In Stage 0 run `stage0-1`, 39 of 100 GSM8K development answers reached the limit of 256 new tokens.
The gate of section 7 allows 5%.

## Change (owner decision, 2026-12-29)

`max_new_tokens` for GSM8K is **512** instead of 256. It applies to every GSM8K generation of this
study. The gate stays at 5%. NQ-Open and TriviaQA stay at 48.

The 100 GSM8K pilot rows are run again, and only those, to measure truncation and time at 512. If
truncation is still above 5%, another amendment is written before the draw. The GSM8K rows of the
label audit come from the new run.
