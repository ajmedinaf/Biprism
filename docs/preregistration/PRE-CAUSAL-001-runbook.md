# PRE-CAUSAL-001 runbook (commands, in order)

Paths are relative to the lab root (`<lab>`) and use the layout of the earlier studies; adjust them if a folder differs. Activate the research environment first (`.\environments\Activate.cmd`). Every command creates a new run directory and refuses to overwrite.

Note, 2026-12-23: the local path of the lab root was replaced with `<lab>` for privacy, at the owner's request. No command, parameter or step changed.

| # | Step | Needs | Command (abridged) |
|---|---|---|---|
| 1 | G0, development answers and vectors at layers 13, 17, 21 | GPU, about 25 min | `python -m biprism.run_causal_study capture-dev --config experiments/Configs/capture_layer17.toml --study-config configs/causal_study_1.toml --data-path dataset/NQ-Open/nq_open_all_v2.tsv --dev-run experiments/Runs/exp017-gen-nqopen-dev --out-root experiments/Runs --run-id causal1-capture-dev` (exit code 2 and `v5_passed: false` mean stop and report) |
| 2 | Fit directions, controls, sigmas | CPU | `python -m biprism.run_causal_study fit --study-config configs/causal_study_1.toml --data-path dataset/NQ-Open/nq_open_all_v2.tsv --capture-run experiments/Runs/causal1-capture-dev --dev-judge experiments/Runs/exp017-judge-nqopen-dev/judgments.jsonl --out experiments/Frozen/frozen-causal-1.npz` |
| 3 | Smoke test on 20 development rows (not a study run) | GPU, a few minutes | `... generate --smoke 20 --dev-run experiments/Runs/exp017-gen-nqopen-dev --block primary --only noop a17_target_p a17_target_m --frozen experiments/Frozen/frozen-causal-1.npz --run-id smoke-causal1 ...` |
| 4 | Freeze: annotated tag `causal-freeze-1` on a clean commit that lists the SHA-256 of the note, the config, `frozen-causal-1.npz` and `.json`, the draw file and the NQ-Open table | | `git tag -a causal-freeze-1 ...` |
| 5 | G1 + G2 + G3, primary block (13 conditions, one run per condition or per group of conditions) | GPU, about 20 h | `... generate --block primary --draw docs/validation/pre-causal-001-draw.json --freeze-tag causal-freeze-1 --frozen ... --run-id causal1-noop --only noop`, then the other conditions with `--noop-run experiments/Runs/causal1-noop` |
| 6 | Audit file of 40 steered answers; the author labels `author_label` as `correct` / `incorrect` / `ambiguous` | CPU, author | `... audit --runs <primary runs> --out-dir <attachments folder>` |
| 7 | Analysis, once | CPU | `... analyze --runs <all runs> --author-labels <labelled file> --audit-key <KEY file> --out experiments/Runs/causal1-result.json`; it lists targets whose control block must be run |
| 8 | Control block for each listed target | GPU, about 18 h each | `... generate --block controls --target a17 ...`, then analyse again into a new result file |

`generate` on study rows refuses to start without the tag `causal-freeze-1` and a clean working tree. `--smoke` needs a run id starting with `smoke-` and only reads development rows.

## Notes after the first development run (2026-12-02)
- Run `generate` from the repository worktree or with absolute paths for the lab files; the unrelated-prompts file is now resolved from the repository root.
- The first `fit` wrote `experiments/Frozen/frozen-causal-1.npz` and `.json` with the old field name `l2_scores`. Rename both to `frozen-causal-1-firstfit.*` (they are not the frozen file) and run `fit` again with the updated code; the seeds are fixed, so the directions are identical. Compare `directions_sha256` of the two npz files as a reproducibility check.
