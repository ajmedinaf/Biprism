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
