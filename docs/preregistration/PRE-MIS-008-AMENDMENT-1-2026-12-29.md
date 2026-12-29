# PRE-MIS-008, amendment 1 (SQ4 sample size), 2026-12-29

Status: frozen with `PRE-MIS-008-AMENDMENT-1-freeze.json`, **awaiting the owner's approval**. Made before any run: no GPU job, no draw, no answer and no label exists.

Amended text: `PRE-MIS-008-SELF-KNOWLEDGE.md`, SHA-256 `9724830bb2948e224dfa9137cb671df2187db029bec7d5aa31be8db4bc46309c`. That file and its manifest are unchanged. Where this amendment and that text differ, this amendment holds.

## 1. Reason

The owner did not approve the freeze: with about 500 held-out items, SQ4 detected a true gain of 0.02 about one time in three. The owner asked for at least 80% and preferred more sample over a softer verdict. The other sub-questions, all thresholds and all gates are unchanged.

## 2. The target

The rule stays: SUPPORTED if the lower 95% bound of Brier(M0) − Brier(M1) is above 0.01.

For 80% power at a true gain of 0.02, the standard error must be at most 0.01 / (1.960 + 0.842) = 0.00357.

The unit is the **item**: the four disrupted rows of an item are first averaged into one paired difference, and sigma is the standard deviation of that difference across items. No assumption about the correlation of the four rows is needed. With the planning value sigma = 0.15 (a judgement, as before), 80% needs 1,766 held-out items. 1,800 items give a power of 0.81.

## 3. Sample (replaces the SQ4 items of section 9 and the SQ4 line of section 10)

- **A separate SQ4 draw** from unseen NQ-Open rows, disjoint from the 3,000 rows of SQ1, SQ2, SQ3 and T and from every earlier study. Draw seed `20270107`, split seed `20270108`. SQ1, SQ2, SQ3 and T are not affected.
- Up to 16,000 rows are drawn, in a fixed random order. Each block is assigned to development or held out by the split seed, before any generation.
- Rows are answered clean, in draw order. A row enters SQ4 if its clean answer is correct.
- **Development:** the first 800 qualifying items in development blocks.
- **Held out:** the first n qualifying items in held-out blocks, with n set below. The stop depends only on the count of clean-correct answers, never on a disrupted answer or a report.
- Four disruptions per item, as before.

**Setting n.** After the development run and before any held-out row is answered:

n = max(1,800, ceil((2.802 × sigma_dev / 0.01)²))

sigma_dev is the item-level standard deviation of the paired Brier difference from cross-fitted development predictions. The mean of that difference does not enter the rule. n is capped at 4,000. n and sigma_dev go in the selection manifest, pushed before the held-out run.

## 4. Feasibility

- **Rows.** NQ-Open has about 91,500 rows. About 16,000 ids appear in files of the repository; the laboratory folder may hold more. The exclusion scan (Stage 0) settles the eligible count.
- **Items needed.** 800 + 1,800 = 2,600 clean-correct items. At an accuracy of 0.35 to 0.42 (the earlier measured accuracy was 0.42 under a judge; the string rule may score lower) this is about 6,200 to 7,400 clean answers.
- **Compute.** A rough estimate, not a measurement: 10 to 20 hours of unbatched generation on the RX 9070 XT. Stage 0 measures the real time per item. The run is split into resumable write-once shards, so it can span several sessions. A shard stopped by a crash is kept and its missing rows are run in a new shard; no finished row is run again.
- **Budget rule, fixed now.** If Stage 0 projects more than 40 GPU hours for SQ4, or the exclusion scan cannot supply the rows, a further amendment is written **before the draw** with the largest feasible n and its detectable size, and the owner approves it.

## 5. What a negative SQ4 says (added to the reading in section 9)

The verdict stays SUPPORTED or NOT SUPPORTED. It is printed with:

- the estimate and its 95% interval, so the upper bound shows which gains are excluded;
- the detectable size at 80% power from the realised standard error: 0.01 + 2.802 × SE.

If n hits the cap of 4,000, or the rows or the budget force a smaller n, the README states: "A negative SQ4 does not rule out gains below [that size]."

A qualifying count below n when the 16,000 rows are used up is reported the same way, with the items obtained.

## 6. Owner's notes recorded (2026-12-29)

- The licences of TriviaQA and GSM8K are verified as a blocking Stage 0 step before any data draw (already section 4).
- The download of the small local sentence-embedding model for B5 is approved.
- SQ4 being stricter than the brief is accepted; no self-monitoring claim is made unless it passes, and section 2 still holds.
- The layer-0 definition of B2 is confirmed.
