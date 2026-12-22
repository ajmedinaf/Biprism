# biprism.core: public API and boundary

Status: stage 2 design. The API below is what exists in `biprism.core` after PR #3 (merged at `1128ee5`). The batching and declarative-runner sections are a design proposal and are not implemented.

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

## Batching (design, not implemented)

Goal: support batches in `capture` and `intervene` while keeping `batch_size = 1` byte-identical to today.

- `ActivationRecorder` gains an optional `batch_size` (default 1). With 1, the code path is the current one.
- Padding side and attention masks are taken from the tokenizer and stored in `CaptureMeta`, so the readout position (last real token) is computed per row, not at a fixed index.
- Equivalence test: for a fixed set of prompts, batch sizes 1 and k must give identical arrays up to a tolerance that is stated in advance, and the readout indices must match.
- No change to frozen studies: their configs keep `batch_size = 1`.

## Declarative runner, Evidence Ladder (design, not implemented)

Input: a TOML file naming a Hugging Face model and revision, the layer, the dataset file and its SHA-256, the baselines, and the controls.

Single command, fixed order of rungs:

1. Behavioural baselines: output probability, self-consistency, semantic entropy.
2. Internal probe with nested out-of-fold fusion (`analysis.run_ladder`).
3. Mandatory negative controls: permuted labels, random features, question-state only.
4. Causal check: steering at ±2σ, mean ablation, orthogonal-direction control.
5. Write-once manifest with SHA-256 of inputs and outputs, and an automatic Markdown report.

Rules carried over from the protocols: the runner refuses to overwrite a finished run; a rung that fails stops the ladder and is recorded; no metric or threshold is chosen after results are seen. Each rung's pass criterion comes from the TOML file and is hashed with it.

## Open questions for review

1. Should the declarative runner live in `biprism.core` or in a separate `biprism.runner` layer that uses the core?
2. Should the TOML schema be frozen with a preregistration before its first real run?
