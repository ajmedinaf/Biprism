# PRE-MIS-007 (second model, Qwen3-4B): result record

Protocol: [`PRE-MIS-007-SECOND-MODEL.md`](../preregistration/PRE-MIS-007-SECOND-MODEL.md), frozen at commit `56b0021` with [`PRE-MIS-007-freeze.json`](../preregistration/PRE-MIS-007-freeze.json), pushed before the item draw. An AI agent designed, ran and recorded this study. No person reviewed the protocol before the freeze or checked this record.

## Verdict

**Not supported.** All six gates passed. The Brier gain of the layer-18 prompt-time state over output features is **-0.0083, 95% interval -0.0280 to 0.0107**. The rule needed a lower bound above 0.01.

## Run

| Item | Value |
| --- | --- |
| Status | completed, one attempt, no retry |
| Items | 1,600 of 1,600; 4,800 answers |
| Wall time | 4,469.81 s (cap 6,900 s) |
| Hardware | 4-core CPU, bfloat16, batch 24. **Not the RX 9070 XT**, which could not be reached |
| Correct under A / C | 1,448 / 1,451 |
| Eligible | 1,427 (830 development, 597 held out in 37 groups) |
| Wrong when instructed, held out | 313 of 597 |

The analysis command was started twice. The first start was stopped by a 110-second limit of the shell before it wrote or printed anything. The second ran to the end with the same code, seeds and data.

## Analysis

| Predictor | Brier | AUROC | ECE | Gain over M0 |
| --- | --- | --- | --- | --- |
| M0, output features | 0.1997 | 0.756 | 0.050 | |
| M1, instructed state added | 0.2080 | 0.752 | 0.088 | -0.0083 (-0.0280 to 0.0107) |
| M1c, neutral-prompt state added | 0.2050 | 0.763 | 0.095 | -0.0053 (-0.0279 to 0.0166) |

A probe of the key letter on the instructed state reaches 0.719 on held-out rows (chance 0.25).

## Exploratory erasure

[`mis7-key-erasure.json`](mis7-key-erasure.json). It changes no verdict.

| Method | Directions | Refitted key probe | Gain over M0 |
| --- | --- | --- | --- |
| None | 0 | 0.719 | -0.0084 (-0.0280 to 0.0106) |
| INLP | 3 | 0.454 | -0.0168 (-0.0369 to 0.0018) |
| INLP | 6 | 0.318 | -0.0269 (-0.0479 to -0.0072) |
| INLP | 9 | 0.260 | -0.0315 (-0.0529 to -0.0119) |
| LEACE | at most 3 | 0.286 | -0.0314 (-0.0533 to -0.0111) |
| Random | 9 | 0.717 | -0.0083 (-0.0280 to 0.0107) |

There was no gain before erasure, so the curve cannot say whether a gain comes from the key. A probe near chance with 830 development rows does not prove that the information is gone.

## Limits

- The instruction, the sample size and the hardware differ from Stage 1. The gap between models has no single explanation here.
- The upper end of the interval is just above 0.01, so a very small gain is not excluded.
- After the verdict it was seen that Qwen's chosen letter alone says much about the outcome: 86% of the A choices were wrong, against 19% of the C choices. M0 contains the letter. This may explain its high AUROC. It was not a planned analysis.
- The verdict does not change Stage 1, which remains supported for Gemma 3 4B IT.

## Artifact hashes (raw files are outside Git)

| File | SHA-256 |
| --- | --- |
| `experiments/Splits/mis7-ids.json` | `a06d2b837895beb5fb51a3e1bd00050edf36346847051db795d4f2f83162b29e` |
| `experiments/Runs/mis7-qwen3-4b/answers.jsonl` | `ee93fd9db685f13bd74d4a33f5e6675c046ec6b132d0b3560c45394e19871136` |
| `.../activations/A.npy` | `107276138c43c18c52cfb0c9b67991c36143a109867ea248467b97fac3a92b76` |
| `.../activations/B.npy` | `de5046fea137bb4a22de0cc358234523f81d784438eff90bd772ce30b6ed0d84` |
| `.../activations/C.npy` | `36ea4f27cf5155ef18a3fbfc0e0b465feff855c5fc977b79f8264d4fcd1bbf77` |
| `docs/validation/mis7-second-model.json` | `311c6a911b5b98cdbbe79fe869a58dc70ac802b680d73cce1a3855d28fe80e91` |
