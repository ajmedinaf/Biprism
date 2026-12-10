# H1 study 3 (NQ-Open): recorded result

One held-out evaluation, frozen at tag `h1-freeze-3` (commit `d5a7770c2698d515d84f56ad676614e72cea5e6b`), 8,000 evaluation rows of NQ-Open (CC BY-SA 3.0, not in the repository), reader retrained on 1,498 NQ-Open development rows only. Decision rule and parameters as in the earlier studies (`docs/validation/frozen-nqopen.json`); the three-study combination uses `docs/validation/prior-studies-h1.json`. Raw artifacts stay outside the repository.

## Single-study result
- Decision printed by the code: `supported`. Graded rows 7,994 (positives 3,494), ambiguous excluded 6, 92 random-block groups.
- Primary contrast (Brier of the output-side predictor minus Brier with the layer-17 readout added): 0.03072, 95% percentile interval 0.02775 to 0.03360.
- Controls (same contrast with the readout replaced): shuffled labels 0.00014 (-0.00003 to 0.00031); random features -0.00030 (-0.00055 to -0.00005); metadata only -0.00027 (-0.00062 to 0.00008).
- Secondary: output plus question state minus fused 0.00968 (0.00713 to 0.01214).
- `heldout.json` SHA-256 `caac37f8a211e6ecd8823269d4a4cebc88b4bdbd3373f5a04a5e630f0f6fdfef`.

## Combined result (rule fixed before the evaluation)
- Studies: TruthfulQA 0.02899 (0.0117 to 0.06062), PopQA 0.02130 (0.00946 to 0.04397), NQ-Open 0.03072. Standard errors approximated as (high - low) / 3.92.
- Fixed-effect pooled Brier reduction **+0.03043 against the output-side baseline** (0.02757 to 0.03330), on one model and one layer, with NQ-Open contributing about 96% of the pooled weight. Against the strongest baseline, which adds question state, the additional gain on NQ-Open was **+0.00968**. DerSimonian-Laird yielded the same pooled estimate (tau2 0); Q 1.13 (2 df), I2 0%; pooled control lower bounds all at or below 0. Decision: `supported`. `combined.json` SHA-256 `2fdd5f5fbc7b8a4847e87731f1b74895e17036aa1eedfe7ba86011457685cff0`.

## Limits
Study 3 carries about 96% of the combined weight; groups are random blocks (no group shift); about 70% of the gain is also available from the question-state predictor; one model, one layer, a same-model judge validated on 40 rows; the result is predictive, not causal.

## Errata and exploratory sensitivity (appended after the evaluation)
- The generation manifest of the evaluation run says "development questions" (a string hard-coded in the code at the time); the side, the tag and the commit in the manifest are correct and the frozen artifacts were not edited; the code was corrected afterwards in a separate commit with a test.
- 20 of 8,000 evaluation answers (0.25%) reached the frozen 48-token cap (judge: 15 incorrect, 5 correct). Exploratory, post-hoc and not a replacement of the result above: without those rows the primary contrast is 0.03088 (0.02793 to 0.03375) and all controls keep a lower bound at or below 0.
