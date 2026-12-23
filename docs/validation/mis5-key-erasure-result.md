# Key-letter erasure on the Gemma states of PRE-MIS-005: record

**Exploratory. It was not preregistered, it uses held-out rows that had already been seen, and it changes no verdict.** PRE-MIS-005 stays "cannot be established".

The owner ran `biprism.key_erasure` on the laboratory machine and committed the output in `c0b64e7`. An AI agent checked the file and wrote this record. The agent did not see the raw states.

After the run, the owner asked to replace the local path in the `source_run` field with the relative path `experiments/Runs/mis5-stage2`. No other field changed. SHA-256 before: `cf279bf7f39812101996cb698b918b817a6c1aad97f28ae3f55e29bc29aa0ec6`; after: `d50b8ec25baaa52a858cfa2d45aed95ef7bd5d65a9f7232cbf530c1de6292f34`.

| Check | Result |
| --- | --- |
| Rows | 6,235 eligible, as in PRE-MIS-005; 3,738 development, 2,497 held out in 37 groups |
| First projection against PRE-MIS-005 | Probe 0.9411 against 0.9415; gain 0.1325 against 0.1326. The outcome model is refitted here, so small differences are expected |
| Hash of the states | `9692b64bacf0ca807abb2937591d4a291e3a79e587fa3cf88fe8ece433b0d646` in the output. The repository holds no earlier hash to compare it with |

| Method | Directions | Refitted key probe | Gain over M0 (95% interval) |
| --- | --- | --- | --- |
| None | 0 | 0.951 | 0.1324 (0.1227 to 0.1415) |
| INLP | 360 | 0.479 | 0.1024 (0.0935 to 0.1116) |
| LEACE | at most 3 | 0.241 | 0.1020 (0.0924 to 0.1113) |
| Random | 360 | 0.943 | 0.1331 (0.1238 to 0.1418) |

## What it shows

- INLP stopped at its limit of 120 rounds. It did not reach the 0.30 stopping point.
- LEACE brings the refitted probe to 0.241, the accuracy of always naming one letter. 77% of the gain remains. Most of the gain does not need a linearly readable key.

## What it does not show

- What carries the remaining gain. It may be the difficulty of the question, a nonlinear trace of the key or the decision to comply.
- That the lost part of the gain was due to the key. Erasure also removes what correlates with it.
- A difference in kind between Gemma and Qwen3-4B. The Qwen probe had 830 development rows, and the instruction and the hardware were also different.

A preregistered test would use LEACE as the control, with the same refitted-probe gate, on fresh questions.
