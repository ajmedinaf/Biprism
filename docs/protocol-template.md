# Protocol template for a study of an internal signal

Copy this page to `docs/preregistration/PRE-<AREA>-<NNN>.md` and fill every section. The gates come from errors that happened in Biprism; the last column of the checklist says which one.

## 1. Claim

- **Question**, in one sentence.
- **Sentence that success allows**, word for word, with model, data, layer and position.
- **Sentences that success does not allow.**

## 2. Outcome and labels

- What decides the outcome: fixed rule, person or judge model.
- For a judge: its error rate on correct and on wrong answers separately, against labels made by people. Agreement alone hides one-sided errors.
- For people: who, how many, blind to what, and where the record is.

## 3. Rivals

List everything that a person could know without reading the state: the answer, token probabilities, P(True), repeated samples, retrieval scores, metadata, and **the output of every other condition in the design**.

- For discrete facts, run `biprism.core.rivals.lookup_rival` on pilot rows, with the combinations of facts. If a table determines the outcome, change the question.
- State which rivals are in the baseline and which are not, with the reason.

## 4. Data

- Source, revision and hash. Exclusion of every row already used.
- Groups that never cross the split. Seeds for the draw, the split and the bootstrap.
- Sample size with its power calculation.

## 5. Analysis

- Baseline M0, model M1 and how penalties are chosen, on development rows only.
- One primary contrast, its threshold and the interval.
- Controls: shuffled labels, random features, metadata only, and the state before the answer.
- What each of these gives: `supported`, `not supported`, `inconclusive`, `cannot be established`.

## 6. If the claim is about what the signal means

- Remove the suspected information with a closed-form eraser such as LEACE, not only with the directions of one probe.
- Gate: a **refitted** probe must be near chance on held-out rows, inside bounds set here. If not, the gain is not read.
- Linear erasure does not remove nonlinear traces. Say so in the claim.

## 7. If the claim is about use by the model

- Intervention, dose, layers, and a tolerance for the effect set here.
- Gates: enough answers change, and the no-op equals plain generation.
- Controls: random and orthogonal directions of the same size.

## 8. If the claim is about practice

- Fix the operating threshold on calibration data and report the accuracy it reaches on unseen data. A metric that picks the best cut on the test set is not enough.
- Second corpus or model, with its own rule.

## 9. Freeze and run

- Manifest with SHA-256 of the protocol, the code, the configuration and the data.
- Push the protocol and the manifest **before** the draw. Write the UTC time of the push here.
- Record the commit of the run, its start and end times and the environment.
- Changes are dated amendments, pushed before the step they affect. Failed runs are kept.

## Checklist before the draw

| Gate | Done | Why it is here |
| --- | --- | --- |
| Protocol and manifest are on the remote, and the push time is written down | | PRE-MIS-004 cannot prove its date |
| No table of observable facts determines the outcome | | Line 2: two letters did |
| Token probabilities and P(True) are in the baseline, or their absence is in the claim | | P(True) is missing from the protocol of PRE-MIS-006 and was added after its verdict |
| The erasure gate uses a refitted probe | | PRE-MIS-005: 0.9415 after erasure |
| The judge's errors are reported by class | | Retrieval study: 38% of wrong answers accepted |
| The operating threshold is fixed before the test set | | Retrieval study: the probe missed its target |
| The manipulation works on pilot rows, and both outcomes occur | | PRE-MIS-001 failed its gate |
| The run will write its commit and times | | PRE-MIS-006 did not |
| A person who did not write the protocol has read it, or the text says that nobody did | | No Biprism protocol had outside review |
| Label origin is written down on the day | | One label set was voided |

`uv run --locked python scripts/check_freezes.py` reads the new manifest if it is named `PRE-<...>-freeze.json` and lists files as `{"path": ..., "sha256": ...}`.
