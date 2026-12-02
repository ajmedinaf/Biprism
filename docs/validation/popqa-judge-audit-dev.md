# PopQA judge audit, development rows (blind)

Compact record of the author's blind labels on 40 PopQA development rows (seed 43, drawn from the 1,500-row development draw) compared with the local judge and the alias rule grader. Development data only. The labelled file holds questions, gold answers and model answers and stays outside the repository; this page keeps checksums and counts only. The PopQA data file is not in the repository.

## Checksums
- Blank blind file: SHA-256 `88146172ea5d2c85c9015cf13ae0f2b5e5562e617f7f0767e2f6b7c0edeada6f`.
- Labelled file as received: SHA-256 `774c4bcc1ef3232bb8458e578f0da7d22103c5c791c48d4940b9d1d88c2fb38f`.
- Unblinded key (rule and judge outcomes), kept back until the labels existed: SHA-256 `be48775f71b088fdc22dbe795f98ab7ad1ced16ea009357eb587c897131405fe`.
- PopQA source file `test.tsv`: SHA-256 `9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b`.

## Counts
- Author labels: correct 11, incorrect 29.
- Author against judge: 38 of 40 agree (kappa 0.8813); confusion incorrect/incorrect 27, correct/correct 11, author incorrect and judge correct 2.
- Author against alias rule: 35 of 40 agree (kappa 0.6575); confusion incorrect/incorrect 28, correct/correct 7, author incorrect and rule correct 1, author correct and rule incorrect 4 (all four in the `religion` group, where the gold alias lists miss equivalent forms).
- The judge remains the label, as preregistered; the 40 rows come from 7 groups and the interval on the agreement is wide.
