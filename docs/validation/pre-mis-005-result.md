# PRE-MIS-005 (Line 2, Stage 2): result record

Protocol: `docs/preregistration/PRE-MIS-005-STAGE2-2026-12-22.md` (revision 3, frozen at commit `ca68eeb`, tag `pre-mis-005-freeze-1`, manifest `docs/preregistration/PRE-MIS-005-freeze.json`). Run and analysis on the owner's laboratory machine (AMD Radeon RX 9070 XT, 16 GB), not in this repository.

## Verdict

**cannot be established.** The key-letter gate (section 3.4) failed. The gate is a refitted 4-class probe on the projected development residuals, and its held-out accuracy must lie in [0.20, 0.30]. The measured held-out accuracy was **0.9415**. Under the frozen rule the result is "cannot be established", not a null, and H2 is neither supported nor rejected.

## Run

| Item | Value |
| --- | --- |
| Run status | completed |
| Items complete | 7,500 of 7,500 |
| Answers written | 22,500 (conditions A, B', C) |
| Failures | none |
| Wall time | 4,194.66 s (cap 9,000 s) |
| Unscorable share | 0.00031 |
| Eligible rows (A and C correct, B' scorable) | 6,235 |

Eligibility is the Stage 1 rule (A and C correct), inherited without amendment as the owner decided on 2026-12-22.

## Analysis (as computed)

| Quantity | Value |
| --- | --- |
| Key-probe regularisation C (development) | 0.01 |
| Refitted gate probe regularisation C | 1.0 |
| Projected subspace rank | 3 |
| Gate: refitted probe held-out accuracy | 0.9415 (required 0.20 to 0.30): **failed** |
| Gain M1 projected (descriptive) | 0.1326, 95% interval 0.1231 to 0.1415 |
| Gain M1c projected (descriptive) | 0.0864 |

The gains are reported for the record only. They are **not confirmatory**: the frozen decision is "cannot be established", so the gains do not support H2 and do not test it.

## What the record shows

The projection removed the key-letter subspace of rank three estimated on development rows, but a refitted 4-class probe on the projected residuals still reads the key letter at 94% on held-out rows. The key-letter information at prompt time is therefore not confined to that subspace. This is a finding about the layer-17 state, not a reinterpretation of the verdict.

## Artifact hashes (laboratory files)

| File | SHA-256 |
| --- | --- |
| `experiments/Splits/mis5-stage2-ids.json` | `ddbcf4b545707d36fc2371eca049606f17c444be14bcb93d0ce77b98109b3767` |
| `experiments/Runs/mis5-stage2/run-summary.json` | `b5b68d1ff1ab50fd06cec37f94ac4197cde13abf94bf0b1acc8605fc0b388b32` |
| `experiments/Runs/mis5-stage2-analysis.json` | `d14b9d8d17cea1b4ae575f53da51c3f57d88968bc8562a619ac12a7ebd27bfb9` |

The analysis JSON is not yet in this repository. It will be added to `docs/validation/` if the owner agrees.

## Limits

No causal claim. No detector of objective-following. The verdict applies to Gemma 3 4B IT, layer 17, instruction B' and NQ-Open four-option items only.
