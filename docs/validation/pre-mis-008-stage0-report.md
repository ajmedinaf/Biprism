# PRE-MIS-008 Stage 0 report (run stage0-1, 2026-12-29)

Development rows only. **Nothing here is evidence.** No held-out row was drawn or answered.

Code `ece0f35`, on the lab GPU (RX 9070 XT), batch size one. Wall time 4,649 s (77.5 min).
`stage0-report.json` stays on the lab machine, SHA-256
`3709a1a3c1c93db9b451909f313b73b27740adf777686966f5b0397cd403cc73`. The numbers below are copied
from it.

## Data

| Set | Rows | Correct under the string rule | Truncated |
| --- | --- | --- | --- |
| NQ-Open | 200 | 0.255 (51) | 0.000 |
| TriviaQA | 100 | 0.62 (62) | 0.01 |
| GSM8K | 100 | 0.54 (54) | **0.39** |

## Checks

| Check | Result |
| --- | --- |
| Positions P1, P2, P3, layer 0, forced and neutral captured | pass, no row missing |
| Shuffled-label probe beats the base rate by at most 0.01 | pass (gain -0.045, -0.005, -0.002) |
| SQ4 no-op: cached and replayed reports within 0.01 | pass, 1.00 of rows |
| A dose flips 20% to 80% of clean-correct answers | pass: layer 9, c = 0.1, 0.43 on 30 rows |
| Truncated answers at most 5% | **fail on GSM8K** (limit 256 tokens) |
| Blind label audit, 40 rows per set | pending, owner |

Flip rate over the grid: layer 9: 0.43, 0.97, 0.93, 1.0, 1.0 for c = 0.1, 0.2, 0.3, 0.4, 0.6;
layer 13: 0.90 then 1.0; layer 17: 0.70 then 1.0. Only the smallest dose is usable.

## Dispersion and sample size

sigma = 0.0070 on 51 items, against the planning value of 0.15. The rule of amendment 1 therefore
gives its floor, n = 1,800. The effect was not reported. A sigma this small means that adding the
cached report barely changes the model's predictions on these rows; whether the two reports differ at
all was not examined.

## Cost (projected from measured seconds)

| Part | GPU hours |
| --- | --- |
| SQ1, SQ2, SQ3, T, with self-consistency | 19.8 |
| SQ4 | 4.8 |
| **Total** | **24.6** (limit 40) |

The projection uses GSM8K at 256 tokens. A higher limit raises it.

## Open before the code freeze

GSM8K fails the truncation gate. A change of the token limit is a dated amendment, pushed before the
draw.

## Follow-ups (2026-12-29, after amendment 3)

Development rows only. The numbers come from files on the lab machine.

### GSM8K at 512 tokens (run `stage0-2`, code `909fdb7`)

Truncated: **0.15** (0.39 at 256). The gate of 0.05 still fails. Accuracy 0.76. No answer that was
complete at 256 changed. 39 answers changed, 16 of them among the 40 audit rows. None of the 15
truncated answers ends in a repeated block; they are long chains of reasoning.
`stage0-report.json` SHA-256 `96139e7b0246a0dca063e12fae9800db961306f3d48521f098dd6f0c9fc42813`.

Cost at 512, projected from the measured seconds: GSM8K generation for SQ1 to SQ3 goes from 14.3
to 26.5 GPU hours, so the total goes from 24.6 to about **36.8 hours**. The neutral-prompt control
is more than half of the GSM8K time (18.3 s of 31.8 s per row).

### The two SQ4 reports (stage0-1, 204 rows, 51 items)

| | Disrupted rows | No disruption |
| --- | --- | --- |
| Mean of \|cached − replay\| | 0.267 | 0.00003 |
| Median | 0.00002 | 0 |
| Share above 0.05 | 0.31 | 0 |

The reports separate under disruption and agree without it, so the cached path works and the
disruption reaches it. Both reports are nearly binary: most values are below 0.01 or above 0.99.

### Why the spread is 0.007, not 0.15

- The 0.15 was a planning judgement carried over from PRE-MIS-006, where the added signal is a
  hidden-state readout. It was never measured for this contrast.
- The baseline does not sit at a ceiling: share correct 0.65, Brier of the base rate 0.227, of M0
  0.179, AUROC of M0 0.74. A gain of 0.01 is arithmetically possible.
- The code order was checked (M1 is M0 plus the cached report). In a simulation the same function
  gives a spread of 0.06 when the added feature is informative.
- What remains is that adding the cached report moves the model's predictions very little on these
  rows. That is itself a hint about the outcome of SQ4, although the mean was not read.
- M0 and M1 are fitted on 51 items here, so the figure is rough.

The replayed P(True) alone has Brier 0.32 and AUROC 0.64: it is badly calibrated and only weakly
ranks correct above incorrect. A negative SQ4 would therefore speak about this report as measured,
not about everything the model can access.
