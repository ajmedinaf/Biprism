# biprism.core: public API and boundary

Status: the API below is what exists in `biprism.core` after PR #3 (merged at `1128ee5`). Batching helpers and the `biprism.runner` package are implemented on the stage 2 branch with CPU and synthetic tests only; no GPU run has been done. The runner has no CLI; it is a library that takes model and sampler callables.

## Boundary

- `biprism.core` holds dataset-agnostic, model-agnostic machinery: model loading, activation capture, SAE, metrics, splits, provenance, behaviour baselines, probes, directions and interventions, nested out-of-fold analysis, and meta-analysis.
- Study protocols stay outside the core: `nqopen`, `answers` and `substitution` (NQ-Open prompts and substitution rules), `judge` (its SHA-256 is pinned by `PRE-MIS-006-JUDGING-freeze.json`), the `mis4_*`, `mis5_*`, `mis6_*`, `gen_*` and `causal_*` study modules, and `run_*` drivers.
- Old `biprism.<name>` paths are aliases to the same module objects. Frozen scripts keep working without edits.

## Public API (current)

| Module | Public names |
|---|---|
| `models` | `LogisticRidge`, `group_folds`, `oof_predict` |
| `modelio` | `load_model`, `make_encoder`, `eos_ids`, `count_layers`, `compare_layers` |
| `capture` | `CaptureError`, `ActivationRecorder`, `CaptureMeta`, `validate_capture`, `save_capture`, `load_capture` |
| `sae` | `SaeError`, `JumpReluSae`, `from_arrays`, `load`, `reconstruction_metrics` |
| `metrics` | `brier`, `auroc`, `ece`, `paired_group_bootstrap` |
| `splits` | `SplitError`, `assign_group`, `build_split`, `save_split`, `load_side` |
| `provenance` | `ProvenanceError`, `sha256_file`, `new_run_id`, `git_state`, `package_versions`, `environment_info`, `RunManifest`, `create_run_dir`, `write_manifest`, `read_manifest` |
| `text` | `tokens`, `Tfidf` |
| `behaviour_baselines` | `normalized_equivalence`, `Clustering`, `cluster_answers`, `self_consistency`, `semantic_entropy`, `entailment_equivalence` |
| `ptrue` | `build_prompt`, `ptrue_scores` |
| `config` | `ConfigError`, `CaptureConfig`, `load_capture_config` |
| `data` | `DataError`, `file_sha256`, `load_rows`, `split_answers`, `duplicate_questions` |
| `grading` | `normalize`, `is_abstention`, `contains`, `overlap_score`, `grade_simpleqa`, `grade_popqa`, `grade_truthfulqa`, `grade_truthfulqa_v2`, `grade_truthfulqa_v3` |
| `intervene` | `InterveneError`, `load_causal_config`, `readout_direction`, `random_direction`, `orthogonal_direction`, `projection_stats`, `steer`, `ablate`, `grouped_rate_change`, `side_effects_ok`, `decide_causal`, `make_hook` |
| `analysis` | `oof_prior`, `oof_model`, `pick_l2`, `oof_fused_multi`, `oof_fused`, `summarize`, `run_ladder`, `run_ladder_repeated`, `refit_penalties` |
| `combine` | `CombineError`, `se_from_interval`, `fixed_effect`, `dersimonian_laird`, `decide_combined`, `combine_from_files` |

`grading` contains dataset-specific graders. They are kept in the core because the approved plan lists it as dataset-agnostic utilities. Moving the graders into a study layer is an option for a later review.

## Batching (implemented: pure numpy helpers)

Added in `biprism.core.capture`: `pad_batch`, `readout_positions`, `unpad_rows`. Added in `biprism.core.intervene`: `apply_rows`, which applies `noop`, `steer` or `ablate` to real tokens only. `make_hook` and `ActivationRecorder` are unchanged, so existing single-prompt runs are unaffected.

Goal: support batches in `capture` and `intervene` while keeping `batch_size = 1` byte-identical to today.

- `ActivationRecorder` gains an optional `batch_size` (default 1). With 1, the code path is the current one.
- Padding side and attention masks are taken from the tokenizer and stored in `CaptureMeta`, so the readout position (last real token) is computed per row, not at a fixed index.
- Equivalence test: for a fixed set of prompts, batch sizes 1 and k must give identical arrays up to a tolerance that is stated in advance, and the readout indices must match.
- Tests (`tests/test_batching.py`): padded batches equal per-row results for both padding sides and all modes; padding positions are unchanged; invalid inputs are refused.
- Not covered by these tests: the model forward pass with a real padded batch. That needs a model and is for a later GPU-gated step.

## Declarative runner, Evidence Ladder (`biprism.runner`)

Implemented: TOML schema v1 (`config.py`, strict: unknown keys and wrong types are refused), the four-rung orchestrator with injected callables (`ladder.py`), a write-once manifest (`manifest.py`) and a Markdown report (`report.py`). Tests run on synthetic results only.

Input: a TOML file naming a Hugging Face model and revision, the layer, the dataset file and its SHA-256, the baselines, and the controls.

Single command, fixed order of rungs:

1. Behavioural baselines: output probability, self-consistency, semantic entropy.
2. Internal probe with nested out-of-fold fusion (`analysis.run_ladder`).
3. Mandatory negative controls: permuted labels, random features, question-state only.
4. Causal check: steering at ±2σ, mean ablation, orthogonal-direction control.
5. Write-once manifest with SHA-256 of inputs and outputs, and an automatic Markdown report.

Rules carried over from the protocols: the runner refuses to overwrite a finished run; a rung that fails stops the ladder and is recorded; no metric or threshold is chosen after results are seen. Each rung's pass criterion comes from the TOML file and is hashed with it.

## Staged RAG studies (`biprism.rag`)

Schema v2 describes a study with retrieval. Each stage is a separate command with write-once outputs and the hashes of its inputs, so a model is in memory only during its own stage:

`prepare` → `generate` → `sample` → `judge` → `consistency` → `sheet` and `label` → `analyze` (`batching` is an optional check of padded batches).

Backends declare their capabilities. `HFGenerator` has the weights and gives hidden states. `EndpointGenerator` is black-box: it gives text and, when the server returns them, log-probabilities. `biprism.core.selective` holds the risk-coverage curve and coverage at a target accuracy.

## Out of scope: causal rung

The ladder's causal rung (steering at ±2σ, mean ablation and orthogonal controls) is **not implemented** in `biprism.runner`. A causal criterion needs a preregistered target metric, an effect threshold and controls before any run. Choosing those in code now would define a protocol without a preregistration, which the project does not allow. The rung is optional since the PRE-RAG-001 change: with `[causal] enabled = false` the ladder ends after the controls; otherwise the runner records the rung as an error. Implementing it is a separate step with its own protocol. The primitives it would use (`steer`, `ablate`, `apply_rows`, `decide_causal`) are already in `biprism.core.intervene`.

## Decisions (approved 2026-12-23)

1. The runner lives in `biprism.runner`, a layer that uses `biprism.core`. `biprism.core` stays a library of primitives, with no CLI or orchestration.
2. The TOML schema has no preregistration of its own. It carries `schema_version = 1` in code and is tested in CI. Each concrete study file is frozen by SHA-256 in its manifest before its first GPU run.
