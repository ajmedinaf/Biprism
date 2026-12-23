"""Rung callables for the ladder, built from a backend and study rows.

Implemented: baselines (self-consistency and semantic entropy of sampled answers), probe (what
the grouped out-of-fold internal probe adds to those baselines), and controls (permuted labels
and random features in the place of the probe). Causal steering and ablation are not implemented;
the ladder records that rung as an error unless the study file switches it off.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np

from biprism.core.analysis import oof_fused, oof_model, oof_prior, pick_l2
from biprism.core.behaviour_baselines import self_consistency, semantic_entropy
from biprism.core.metrics import paired_group_bootstrap
from biprism.core.models import oof_predict
from biprism.runner.config import RunnerConfig
from biprism.runner.data import Row

FOLDS = 5
SEED = 42
RESAMPLES = 2000


def _paired(y, base, new, groups) -> dict[str, Any]:
    boot = paired_group_bootstrap(y, base, new, groups, resamples=RESAMPLES, seed=SEED)
    return {"gain": boot["estimate"], "ci": [boot["ci_low"], boot["ci_high"]]}


def make_rungs(
    config: RunnerConfig, backend: Any, rows: list[Row]
) -> dict[str, Callable[[RunnerConfig], dict[str, Any]]]:
    y = np.array([r.label for r in rows], dtype=float)
    groups = np.array([r.group for r in rows])
    prompts = [r.prompt for r in rows]

    @cache
    def baseline_scores() -> np.ndarray:
        scores = []
        for i, prompt in enumerate(prompts):
            answers = backend.sample_answers(prompt, config.baseline_k, seed=SEED * 1000 + i)
            scores.append((self_consistency(answers), semantic_entropy(answers)))
        return np.array(scores)

    @cache
    def states() -> np.ndarray:
        """Last-token activations, captured once and shared by the probe and the controls."""
        return np.vstack([v[-1] for v in backend.capture_rows(prompts)])

    def gain_over_baselines(X: np.ndarray, target: np.ndarray) -> dict[str, Any]:
        base = oof_model(baseline_scores(), target, groups, 1.0, FOLDS, SEED)
        l2, _ = pick_l2(X, target, groups, FOLDS, SEED)
        fused = oof_fused(baseline_scores(), X, target, groups, l2, 1.0, FOLDS, SEED)
        return {**_paired(target, base, fused, groups), "l2": l2}

    def baselines(_c: RunnerConfig) -> dict[str, Any]:
        sc, se = baseline_scores().T
        prior = oof_prior(y, groups, FOLDS, SEED)
        fitted = oof_model(baseline_scores(), y, groups, 1.0, FOLDS, SEED)
        return {
            "n": len(rows),
            "k": config.baseline_k,
            "self_consistency_mean": float(sc.mean()),
            "semantic_entropy_mean": float(se.mean()),
            "gain_over_prior": _paired(y, prior, fitted, groups),
        }

    def probe(_c: RunnerConfig) -> dict[str, Any]:
        prior = oof_prior(y, groups, FOLDS, SEED)
        alone = oof_predict(states(), y, groups, l2=1.0, k=FOLDS, seed=SEED)
        return {
            "n": len(rows),
            "reference": "baselines",
            **gain_over_baselines(states(), y),
            "gain_over_prior": _paired(y, prior, alone, groups),
        }

    def controls(_c: RunnerConfig) -> dict[str, Any]:
        rng = np.random.default_rng(SEED)
        perm = gain_over_baselines(states(), rng.permutation(y))["gain"]
        rand = gain_over_baselines(rng.standard_normal(states().shape), y)["gain"]
        return {
            "permuted_gain": perm,
            "random_feature_gain": rand,
            "max_control_gain": max(perm, rand),
        }

    def causal(_c: RunnerConfig) -> dict[str, Any]:
        raise NotImplementedError("the causal rung (steering and ablation) is not implemented yet")

    return {"baselines": baselines, "probe": probe, "controls": controls, "causal": causal}
