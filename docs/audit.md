# Biprism Audit

Biprism Audit answers one question about a RAG assistant that works in Spanish: **which of its answers can be used without human review at a stated accuracy?** It works from answers and numeric signals, so it needs no model weights, GPU or access to the documents. The report is written in Spanish.

**It has no internal probe.** PRE-RAG-001 tested one and did not meet its rule to be included ([result](validation/pre-rag-001-result.md)). On those data, black-box signals alone kept the 90% target in both corpora with a threshold fixed beforehand.

## What you need

- **Questions** from real use, with the full prompt that the assistant would receive (instructions and retrieved passages).
- **A person who labels each answer** as correct, incorrect or ambiguous. Do not replace this person with a small judge model: in PRE-RAG-001 the judge accepted 38% of the wrong answers. The sample must have at least 50 answers with 10 correct and 10 incorrect ones in each of its two parts. 300 or more labelled answers are advisable: with fewer, the usual result is `NOT_CONFIRMED`.

## Steps

```shell
biprism audit collect --questions questions.jsonl --endpoint https://host/v1 --model NAME --out records.jsonl
biprism audit sheet --records records.jsonl --out sheet.csv
# a person fills the last column of sheet.csv with c, i or a
biprism audit fit --records records.jsonl --labels sheet.csv --out audit-1 --target 0.90
biprism audit score --policy audit-1/policy.json --records new.jsonl --out decisions.jsonl
```

1. **`collect`** asks an OpenAI-compatible endpoint. It records log-probabilities and P(True) (when the server returns log-probabilities) and, over 5 samples, self-consistency and semantic entropy. P(True) asks the model whether its own answer is correct, with one more call per answer. It needs 20 top log-probabilities: if the server refuses them, use `--no-p-true`. Its wording is not the one of PRE-RAG-001, because here only the full prompt is known, so the figures of that study do not carry over to it. Use the same options for the audit and for the new answers: `fit` refuses records with different signals, and `score` refuses records that lack a signal of the policy. The key is read from `BIPRISM_API_KEY`. The prompts go to that endpoint and nowhere else. `--nli-dir` compares the samples with a local entailment model instead of comparing their normalised text; use the same option every time.
2. **`sheet`** writes a CSV in random order, without the signals, so that they do not influence the labeller.
3. **`fit`** splits the answers by group into a calibration part and an evaluation part. It fits a logistic score and a threshold on the first and measures them on the second. It writes `policy.json`, `result.json`, `report.md` and `report.html`.
4. **`score`** gives `accept`, `review` or `abstained` for new records.

If you already log answers and signals, skip `collect` and write the records yourself.

## Record format (JSONL)

```json
{"id": "q1", "group": "doc-7", "question": "...", "reference": "...", "answer": "...", "label": "correct", "signals": {"mean_logprob": -0.12, "retrieval_score": 14.2}}
```

| Field | Rule |
|---|---|
| `id`, `answer` | Required. `id` is unique |
| `group` | Questions that share a source document or topic. A group is never split between the two parts. Default: the `id` |
| `label` | `correct`, `incorrect`, `ambiguous` or empty. Ambiguous answers are excluded and counted |
| `signals` | Finite numbers, with the same names in every emitted answer |
| `abstained` | Optional. By default, it is detected from Spanish phrases such as "NO CONSTA" |

## Status

| Status | Meaning | What the policy does |
|---|---|---|
| `CONFIRMED` | On unseen answers, the lower 95% bound (Wilson) of the accuracy of the accepted ones is at the target or above | Accepts above the threshold |
| `NOT_CONFIRMED` | The measured accuracy reaches the target, but the bound does not | Accepts above the threshold; label more answers before relying on it |
| `BELOW_TARGET` | The threshold misses the target on unseen answers | Sends everything to review |
| `NO_SAFE_THRESHOLD` | No threshold reaches the target | Sends everything to review |

## Limits

- The result holds for the assistant, documents and kind of questions in the sample. A change of model, prompt, retriever or documents needs a new audit.
- The target is the accuracy of the accepted answers as a set, not of each one.
- With a few hundred answers the status depends on the random split. On the laws of PRE-RAG-001 (524 answers), 40 seeds gave 15 `CONFIRMED`, 20 `NOT_CONFIRMED` and 5 `BELOW_TARGET`. Fix the seed before looking and do not try others until one passes. The report shows the seed.
- The Wilson bound treats answers as independent. With large groups the real uncertainty is wider.
- It does not certify that an assistant is safe.
