"""Predictor ladder on development data: baselines, internal readout, fusion, controls.

Numpy only. Every number comes from grouped out-of-fold predictions, so no row is
scored by a model that saw its group. Nothing here touches an evaluation split.
"""

from __future__ import annotations

import numpy as np

from biprism.core.metrics import auroc, brier, ece, paired_group_bootstrap
from biprism.core.models import LogisticRidge, group_folds

OUTPUT_COLUMNS = [
    "mean_logprob",
    "min_logprob",
    "mean_entropy",
    "mean_margin",
    "first_token_logprob",
]
L2_GRID = (10.0, 100.0, 1000.0, 10000.0, 100000.0)


def _clip(p):
    return np.clip(p, 1e-6, 1 - 1e-6)


def _logit(p):
    p = _clip(p)
    return np.log(p / (1 - p))


def oof_prior(y, groups, k, seed):
    out = np.empty(len(y))
    for fold in group_folds(groups, k, seed):
        train = np.setdiff1d(np.arange(len(y)), fold)
        out[fold] = y[train].mean()
    return out


def oof_model(X, y, groups, l2, k, seed):
    out = np.empty(len(y))
    for fold in group_folds(groups, k, seed):
        train = np.setdiff1d(np.arange(len(y)), fold)
        out[fold] = LogisticRidge(l2).fit(X[train], y[train]).predict_proba(X[fold])
    return _clip(out)


def pick_l2(X, y, groups, k, seed, grid=L2_GRID):
    """Choose the penalty by out-of-fold Brier on the same development rows."""
    scores = {l2: brier(y, oof_model(X, y, groups, l2, k, seed)) for l2 in grid}
    return min(scores, key=scores.get), scores


def oof_fused_multi(X_out, blocks, y, groups, l2s, l2_out, k, seed):
    """Fusion with nested folds. Each block (with its penalty) becomes one out-of-fold
    logit that is appended to the output features, so no block score is in-sample."""
    out = np.empty(len(y))
    for fold in group_folds(groups, k, seed):
        train = np.setdiff1d(np.arange(len(y)), fold)
        z_train, z_test = [], []
        for X, l2 in zip(blocks, l2s, strict=True):
            inner = oof_model(X[train], y[train], groups[train], l2, k - 1, seed)
            probe = LogisticRidge(l2).fit(X[train], y[train])
            z_train.append(_logit(inner)[:, None])
            z_test.append(_logit(probe.predict_proba(X[fold]))[:, None])
        fuser = LogisticRidge(l2_out).fit(np.hstack([X_out[train], *z_train]), y[train])
        out[fold] = fuser.predict_proba(np.hstack([X_out[fold], *z_test]))
    return _clip(out)


def oof_fused(X_out, X_int, y, groups, l2_int, l2_out, k, seed):
    return oof_fused_multi(X_out, [X_int], y, groups, [l2_int], l2_out, k, seed)


def summarize(y, p) -> dict[str, float | None]:
    # A constant-per-fold predictor (the prior) has no ranking to score; its out-of-fold
    # AUROC only reflects fold base rates, so it is reported as None.
    constant_per_fold = len(np.unique(np.round(p, 12))) <= 10 and len(p) > 100
    return {
        "brier": brier(y, p),
        "auroc": None if constant_per_fold else auroc(y, p),
        "ece": ece(y, p),
    }


def run_ladder(
    y,
    groups,
    meta,
    output,
    internal,
    k=5,
    seed=42,
    resamples=2000,
    l2_out=1.0,
    text=None,
    question_state=None,
) -> dict:
    """Return the ladder, the controls and the paired contrast (output vs output+internal)."""
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    l2_int, grid_scores = pick_l2(internal, y, groups, k, seed)
    text_blocks, text_l2 = ([], [])
    if text is not None:
        text = np.asarray(text, dtype=np.float64)
        l2_text, _ = pick_l2(text, y, groups, k, seed)
        text_blocks, text_l2 = [text], [l2_text]
    preds = {
        "prior": oof_prior(y, groups, k, seed),
        "metadata": oof_model(meta, y, groups, l2_out, k, seed),
        "output": oof_fused_multi(output, text_blocks, y, groups, text_l2, l2_out, k, seed),
        "internal": oof_model(internal, y, groups, l2_int, k, seed),
        "fused": oof_fused_multi(
            output, [*text_blocks, internal], y, groups, [*text_l2, l2_int], l2_out, k, seed
        ),
    }
    if text is not None:
        preds["text_only"] = oof_model(text, y, groups, text_l2[0], k, seed)
    l2_qs = None
    if question_state is not None:
        qs = np.asarray(question_state, dtype=np.float64)
        l2_qs, _ = pick_l2(qs, y, groups, k, seed)
        preds["question_state_only"] = oof_model(qs, y, groups, l2_qs, k, seed)
        preds["output_plus_question_state"] = oof_fused_multi(
            output, [*text_blocks, qs], y, groups, [*text_l2, l2_qs], l2_out, k, seed
        )
    shuffled = rng.permutation(y)
    preds["control_shuffled_labels"] = oof_model(internal, shuffled, groups, l2_int, k, seed)
    preds["control_random_features"] = oof_model(
        rng.normal(size=internal.shape), y, groups, l2_int, k, seed
    )
    preds["control_fused_random"] = oof_fused_multi(
        output,
        [*text_blocks, rng.normal(size=internal.shape)],
        y,
        groups,
        [*text_l2, l2_int],
        l2_out,
        k,
        seed,
    )
    table = {name: summarize(y, p) for name, p in preds.items()}
    # shuffled-label rows are scored against the shuffled labels they were fitted to
    table["control_shuffled_labels"] = summarize(shuffled, preds["control_shuffled_labels"])
    contrast = paired_group_bootstrap(
        y, preds["output"], preds["fused"], groups, resamples=resamples, seed=seed
    )
    control_contrast = paired_group_bootstrap(
        y, preds["output"], preds["control_fused_random"], groups, resamples=resamples, seed=seed
    )
    qs_contrast = None
    if question_state is not None:
        qs_contrast = paired_group_bootstrap(
            y,
            preds["output_plus_question_state"],
            preds["fused"],
            groups,
            resamples=resamples,
            seed=seed,
        )
    return {
        "contrast_question_state_model_minus_fused_brier": qs_contrast,
        "l2_question_state": l2_qs,
        "n": int(len(y)),
        "n_positive": int(y.sum()),
        "n_groups": int(len(np.unique(groups))),
        "output_includes_text_logit": text is not None,
        "l2_internal": l2_int,
        "l2_grid_brier": {str(k_): v for k_, v in grid_scores.items()},
        "table": table,
        "contrast_output_minus_fused_brier": contrast,
        "contrast_output_minus_random_fused_brier": control_contrast,
    }


def run_ladder_repeated(y, groups, meta, output, internal, seeds=(42, 43, 44), **kwargs) -> dict:
    """Run the ladder once per fold seed and report every run plus the median contrast.

    With few groups a single grouped split is noisy; the spread over seeds shows how much.
    """
    runs = [run_ladder(y, groups, meta, output, internal, seed=seed, **kwargs) for seed in seeds]
    estimates = [r["contrast_output_minus_fused_brier"]["estimate"] for r in runs]
    return {
        "seeds": list(seeds),
        "median_contrast_estimate": float(np.median(estimates)),
        "contrast_estimates": estimates,
        "runs": runs,
    }


def refit_penalties(dev: dict, k: int = 5, seed: int = 42) -> dict:
    """Penalties for the held-out evaluation, chosen on development rows only: the grid value
    with the lowest grouped out-of-fold Brier for the text block, the internal readout and the
    question state. ``l2_out`` keeps its fixed default."""
    from biprism.core.text import Tfidf

    y, groups = np.asarray(dev["y"], float), np.asarray(dev["groups"])
    text = Tfidf().fit(dev["docs"]).transform(dev["docs"])
    return {
        "l2_internal": pick_l2(np.asarray(dev["internal"], float), y, groups, k, seed)[0],
        "l2_text": pick_l2(text, y, groups, k, seed)[0],
        "l2_out": 1.0,
        "l2_question_state": pick_l2(np.asarray(dev["question_state"], float), y, groups, k, seed)[
            0
        ],
    }
