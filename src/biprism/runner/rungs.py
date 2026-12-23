"""Rung callables for the ladder, built from a backend and study rows.

Implemented: baselines (sampled answers, normalised equivalence), probe (grouped out-of-fold
internal probe against an out-of-fold prior), and controls (permuted labels and random
features through the same probe). Causal steering and ablation are not implemented here;
the ladder records that rung as an error rather than skipping it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from biprism.core.analysis import oof_prior
from biprism.core.behaviour_baselines import self_consistency, semantic_entropy
from biprism.core.metrics import paired_group_bootstrap
from biprism.core.models import oof_predict
from biprism.runner.config import RunnerConfig
from biprism.runner.data import Row

FOLDS = 5
SEED = 42
RESAMPLES = 2000


def _gain(y: np.ndarray, X: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    prior = oof_prior(y, groups, FOLDS, SEED)
    probe = oof_predict(X, y, groups, l2=1.0, k=FOLDS, seed=SEED)
    boot = paired_group_bootstrap(y, prior, probe, groups, resamples=RESAMPLES, seed=SEED)
    return {"gain": boot["estimate"], "ci": [boot["ci_low"], boot["ci_high"]]}


def make_rungs(
    config: RunnerConfig, backend: Any, rows: list[Row]
) -> dict[str, Callable[[RunnerConfig], dict[str, Any]]]:
    y = np.array([r.label for r in rows], dtype=float)
    groups = np.array([r.group for r in rows])
    prompts = [r.prompt for r in rows]

    def baselines(_c: RunnerConfig) -> dict[str, Any]:
        sc, se = [], []
        for i, prompt in enumerate(prompts):
            answers = backend.sample_answers(prompt, config.baseline_k, seed=SEED * 1000 + i)
            sc.append(self_consistency(answers))
            se.append(semantic_entropy(answers))
        return {
            "n": len(rows),
            "k": config.baseline_k,
            "self_consistency_mean": float(np.mean(sc)),
            "semantic_entropy_mean": float(np.mean(se)),
        }

    def probe(_c: RunnerConfig) -> dict[str, Any]:
        X = np.vstack([v[-1] for v in backend.capture_rows(prompts)])
        return {"n": len(rows), **_gain(y, X, groups)}

    def controls(_c: RunnerConfig) -> dict[str, Any]:
        X = np.vstack([v[-1] for v in backend.capture_rows(prompts)])
        rng = np.random.default_rng(SEED)
        permuted = rng.permutation(y)
        random_X = rng.standard_normal(X.shape)
        perm = _gain(permuted, X, groups)["gain"]
        rand = _gain(y, random_X, groups)["gain"]
        return {
            "permuted_gain": perm,
            "random_feature_gain": rand,
            "max_control_gain": max(perm, rand),
        }

    def causal(_c: RunnerConfig) -> dict[str, Any]:
        raise NotImplementedError("the causal rung (steering and ablation) is not implemented yet")

    return {"baselines": baselines, "probe": probe, "controls": controls, "causal": causal}
