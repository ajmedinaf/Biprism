# PRE-MIS-008 Stage 0 plan

Stage 0 is a pipeline check on development rows. Its numbers are not evidence. No GPU run starts
before the owner approves this plan with its two inputs: the licences and the exclusion scan.

## Approval on record

On 2026-12-29 the owner approved the amended frozen protocol (protocol SHA-256 `9724830b…46309c`,
amendment 1 SHA-256 `848fad08…f752f947`) and asked for the Stage 0 code. The manifests keep their
text as frozen; this line is the record of the approval.

## 1. Licences (checked 2026-12-29)

Full record: [`pre-mis-008-licences.json`](pre-mis-008-licences.json).

| Dataset | Result |
| --- | --- |
| GSM8K | **Cleared.** MIT, in the official repository and on the dataset card. |
| TriviaQA | **Not cleared.** No licence is granted for the data. The official page says the University of Washington does not own the copyright of the questions and documents; the card says `unknown`; Apache-2.0 covers the code only. |

The code refuses to load a dataset that is not cleared, so the pilot cannot start until the owner
decides about TriviaQA. PRE-REL-002 used it, committing only question identifiers and scores
([`docs/licensing.md`](../licensing.md)).

## 2. Exclusion scan

CPU only, on the lab machine, write-once:

    python -m biprism.sk_scan --lab-root <lab-root> --repo-root <clone>

Pass: at least 3,000 unused rows for SQ1, SQ2, SQ3 and T, and enough for the SQ4 draw of up to
16,000. It is wider than earlier scans: any id in any text file of `experiments`, `workspace`,
`docs` or the clone counts as used. Output: `experiments/Splits/mis8-exclusion-scan.json`.

**Result (2026-12-29): passed.** 41,375 unused rows of 91,535 (50,161 used ids), against 19,000 needed
at most. Summary: [`pre-mis-008-exclusion-scan.json`](pre-mis-008-exclusion-scan.json).

## 3. Pilot design (GPU, after approval)

| Set | Rows | Source |
| --- | --- | --- |
| NQ-Open | 200 | rows the scan lists as used |
| TriviaQA | 100 | train split (the study draws from validation and excludes PRE-REL-002 rows) |
| GSM8K | 100 | train split, seed 20270100; the study draw excludes them |

    python -m biprism.sk_fetch  --lab-root <lab-root>
    python -m biprism.sk_stage0 pilot  --lab-root <lab-root> --run-id stage0-1
    python -m biprism.sk_stage0 report --lab-root <lab-root> --run-id stage0-1

One record per row, written once; a stopped run restarts where it was. The report gives:

- missing positions, class counts, truncation, and a shuffled-label probe;
- the SQ4 no-op gate (cached against replayed report with no disruption);
- the flip rate over the (layer, dose) grid, on 30 clean-correct rows;
- the dispersion of the SQ4 contrast and the sample size it implies. The mean of the contrast, which
  is the effect, is computed and discarded. With about 80 clean-correct rows this is a rough figure;
  the study sets n from its 800 development items (amendment 1);
- the GPU hours of the whole study from measured seconds, flagged above 40;
- a blind sheet of 40 answers per dataset for the owner, with the rule's labels in a separate file.

Choices made for the pilot only: batch size one, so the measured cost is the slow case; residual
norms at layer 17 in the dispersion preview, because the study's layers are chosen later.

Not in the pilot code: the question-text baseline (B1), the sentence-embedding assessor of B5 and the
analysis of SQ1, SQ2, SQ3 and T. They need no GPU time to speak of and are written before the code
freeze.

If the projected cost is over 40 GPU hours, work stops and an amendment is written before any draw.

## A fact to correct in the frozen text

The protocol and amendment speak of 3,000 rows of PRE-MIS-006. That study was run on 5,000 items
(its amendment 1). No rule changes: every row of any earlier study is excluded.
