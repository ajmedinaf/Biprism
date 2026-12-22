# Line 1: behavioural baselines (self-consistency and semantic entropy), runbook

Status: **code and CPU tests ready; generation not run.** It needs a preregistered protocol before any run on real rows. Nothing here has been executed on a model.

## What exists

- `src/biprism/behaviour_baselines.py`: `self_consistency`, `semantic_entropy`, `cluster_answers`. Input is k sampled answer strings per question; no model is loaded.
- `tests/test_behaviour_baselines.py`: 8 CPU tests with synthetic answers, including hand-computed values.

## What a run needs (lab machine, not the cloud workspace)

1. Gemma 3 4B IT, bf16, the sampling settings fixed in the protocol (temperature, top-p, max new tokens, seed). k = 5 samples per question, as the owner asked.
2. The same NQ-Open held-out rows used by the Line 1 study, so the baselines are compared on the same units. Rows and ids must be recorded.
3. Equivalence test. The CPU default is normalised string equality (`normalized_equivalence`). This is weak for free text: two correct paraphrases count as different clusters, which inflates semantic entropy. The stronger test (bidirectional entailment with a judge) is a separate decision and must be preregistered; it is not assumed here.
4. For each question: the baseline scores, then the score's AUROC and Brier against correctness, and the gain of the internal readout over each baseline, with the same bootstrap as the Line 1 studies.

## Decisions the owner must make before the run

- Equivalence test: normalised match only, or entailment with a judge (and which judge, given the judge-validity issues recorded in the closure report).
- Whether the baselines are compared on the Line 1 rows only, or also on the Line 2 rows.
- The protocol id and the freeze, before any sample is generated.

## Limits

These baselines measure output consistency, not truth. A consistent wrong answer scores as certain. Comparing the readout against them tests whether the readout adds information beyond consistency; it does not test whether the readout tracks correctness in general.

## Entailment checkpoint (candidate, not yet fixed in a protocol)

Checked on 2026-12-22 from the Hugging Face model API (metadata only; no weights were downloaded).

| Candidate | Revision (commit) | License | Notes |
| --- | --- | --- | --- |
| `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | `b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7` | MIT | DeBERTa-v3-large trained on MNLI among other NLI sets. Closest to the name in the owner's request. About 435 M parameters in safetensors. |
| `microsoft/deberta-large-mnli` | `7296194b9009373def4f7c5dad292651e4b5cf4e` | MIT | DeBERTa v1 large trained on MNLI. Not v3. |

`microsoft/deberta-v3-large-mnli` does not exist on the Hub (the API returns no files). The owner must pick one candidate and the Line 1 baseline protocol must pin its revision and file hashes before any run. Farquhar et al. (2024) is cited in the code, but which checkpoint that paper used was not verified here.

## Stage 2 model candidates (3B to 4B, bf16 fits in 16 GB; nothing downloaded)

| Model | Revision | Parameters (safetensors) | License | Access |
| --- | --- | --- | --- | --- |
| `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | about 4.0 B (about 8 GB in bf16) | Apache-2.0 | open |
| `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | about 3.1 B (about 6 GB) | "other" (Qwen research license; read it before use) | open |
| `meta-llama/Llama-3.2-3B-Instruct` | `0cb88a4f764b7a12671c53f0838cd831a0843b95` | about 3.2 B (about 6.4 GB) | Llama 3.2 Community License | gated: the owner must accept the license on Hugging Face |

Qwen3-4B has the cleanest license and is the first choice for generality. The others are listed for comparison. Any choice needs a protocol before a run.
