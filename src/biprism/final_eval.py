"""The single held-out evaluation: frozen predictors fitted on development, scored once.

Numpy only. Hyperparameters (penalties) are passed in, already frozen on development.
The text encoder is fitted on development texts. Controls are built the same way as the
real predictor: shuffled labels, random features of equal width, metadata only.
"""

from __future__ import annotations

import numpy as np

from biprism.metrics import auroc, brier, ece, paired_group_bootstrap
from biprism.models import LogisticRidge, oof_predict
from biprism.text import Tfidf


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _fit_blocks(dev_blocks, y, groups, l2s, k, seed):
    """Per block: out-of-fold dev logit (for fitting the fuser) and a probe fitted on all dev."""
    z_dev, probes = [], []
    for X, l2 in zip(dev_blocks, l2s, strict=True):
        z_dev.append(_logit(oof_predict(X, y, groups, l2=l2, k=k, seed=seed))[:, None])
        probes.append(LogisticRidge(l2).fit(X, y))
    return z_dev, probes


def _fused_predict(out_dev, out_test, dev_blocks, test_blocks, y, groups, l2s, l2_out, k, seed):
    z_dev, probes = _fit_blocks(dev_blocks, y, groups, l2s, k, seed)
    z_test = [_logit(p.predict_proba(X))[:, None] for p, X in zip(probes, test_blocks, strict=True)]
    fuser = LogisticRidge(l2_out).fit(np.hstack([out_dev, *z_dev]), y)
    return fuser.predict_proba(np.hstack([out_test, *z_test]))


def decide(primary: dict, controls: dict, sug: float, failures: list[str]) -> tuple[str, str]:
    """Apply the preregistered rule and say which condition decided the outcome."""
    if failures:
        return "inconclusive", "; ".join(failures)
    blocking = {name: c["ci_low"] for name, c in controls.items() if c["ci_low"] > 0}
    if primary["ci_low"] > sug and not blocking:
        return "supported", (
            f"supported: primary lower bound {primary['ci_low']:.5f} exceeds {sug} and no "
            "control lower bound is above 0"
        )
    reasons = []
    if primary["ci_low"] <= sug:
        reasons.append(
            f"primary lower bound {primary['ci_low']:.5f} does not exceed the smallest "
            f"useful gain {sug}"
        )
    reasons += [
        f"control {name} has lower bound {low:.5f} above 0" for name, low in blocking.items()
    ]
    if primary["ci_high"] < sug or primary["ci_low"] <= 0 <= primary["ci_high"]:
        decision = "not_supported_or_inconclusive"
    else:
        decision = "inconclusive"
    return decision, "not supported: " + "; ".join(reasons)


def evaluate_heldout(
    dev: dict,
    test: dict,
    frozen: dict,
    sug: float,
    resamples: int = 10_000,
    k: int = 5,
    seed: int = 42,
    n_min: int = 100,
    a_max: float = 0.05,
    test_sens: dict | None = None,
    return_predictions: bool = False,
) -> dict:
    """``dev``/``test`` hold y, groups, output, meta, internal, docs and optionally
    question_state. ``frozen`` holds l2_internal, l2_text, l2_out, l2_question_state.
    ``sug`` is the smallest useful Brier gain written down before the freeze. ``n_min`` is the
    smallest class count and ``a_max`` the largest share of ambiguous verdicts allowed on the
    evaluation split; if either fails the decision is "inconclusive" and the numbers are still
    reported. ``test_sens`` holds the same evaluation rows with ambiguous verdicts counted as
    incorrect (sensitivity analysis; it never changes the decision)."""
    rng = np.random.default_rng(seed)
    y, groups = np.asarray(dev["y"], float), np.asarray(dev["groups"])
    yt, gt = np.asarray(test["y"], float), np.asarray(test["groups"])
    tfidf = Tfidf().fit(dev["docs"])
    text_dev, text_test = tfidf.transform(dev["docs"]), tfidf.transform(test["docs"])
    l2_t, l2_i, l2_o = frozen["l2_text"], frozen["l2_internal"], frozen["l2_out"]

    def fused(blocks_dev, blocks_test, l2s):
        return _fused_predict(
            dev["output"], test["output"], blocks_dev, blocks_test, y, groups, l2s, l2_o, k, seed
        )

    preds = {
        "prior": np.full(len(yt), y.mean()),
        "metadata": LogisticRidge(l2_o).fit(dev["meta"], y).predict_proba(test["meta"]),
        "output": fused([text_dev], [text_test], [l2_t]),
        "internal": LogisticRidge(l2_i).fit(dev["internal"], y).predict_proba(test["internal"]),
        "fused": fused([text_dev, dev["internal"]], [text_test, test["internal"]], [l2_t, l2_i]),
    }
    preds["text_only"] = LogisticRidge(l2_t).fit(text_dev, y).predict_proba(text_test)
    shuffled = rng.permutation(y)
    shuf_probe = LogisticRidge(l2_i).fit(dev["internal"], shuffled)
    z_shuf_dev = _logit(oof_predict(dev["internal"], shuffled, groups, l2=l2_i, k=k, seed=seed))
    z_dev, probes = _fit_blocks([text_dev], y, groups, [l2_t], k, seed)
    fuser = LogisticRidge(l2_o).fit(np.hstack([dev["output"], *z_dev, z_shuf_dev[:, None]]), y)
    z_test = [_logit(probes[0].predict_proba(text_test))[:, None]]
    z_shuf_test = _logit(shuf_probe.predict_proba(test["internal"]))[:, None]
    preds["control_fused_shuffled_labels"] = fuser.predict_proba(
        np.hstack([test["output"], *z_test, z_shuf_test])
    )
    rand_dev = rng.normal(size=dev["internal"].shape)
    rand_test = rng.normal(size=test["internal"].shape)
    preds["control_fused_random_features"] = fused(
        [text_dev, rand_dev], [text_test, rand_test], [l2_t, l2_i]
    )
    preds["control_fused_metadata"] = fused(
        [text_dev, dev["meta"]], [text_test, test["meta"]], [l2_t, l2_o]
    )
    if dev.get("question_state") is not None:
        qs_d, qs_t = dev["question_state"], test["question_state"]
        l2_q = frozen["l2_question_state"]
        preds["output_plus_question_state"] = fused(
            [text_dev, qs_d], [text_test, qs_t], [l2_t, l2_q]
        )

    table = {}
    for name, p in preds.items():
        p = np.clip(p, 1e-6, 1 - 1e-6)
        preds[name] = p
        table[name] = {
            "brier": brier(yt, p),
            "auroc": None if name == "prior" else auroc(yt, p),
            "ece": ece(yt, p),
        }

    def contrast(other):
        return paired_group_bootstrap(
            yt, preds["output"], preds[other], gt, resamples=resamples, seed=seed
        )

    primary = contrast("fused")
    controls = {
        "shuffled_labels": contrast("control_fused_shuffled_labels"),
        "random_features": contrast("control_fused_random_features"),
        "metadata_only": contrast("control_fused_metadata"),
    }
    secondary = {}
    if "output_plus_question_state" in preds:
        secondary["output_plus_question_state_minus_fused"] = paired_group_bootstrap(
            yt,
            preds["output_plus_question_state"],
            preds["fused"],
            gt,
            resamples=resamples,
            seed=seed,
        )
    secondary["output_plus_text_minus_fused"] = primary  # "output" already holds the text logit
    n_pos, n_neg = int(yt.sum()), int(len(yt) - yt.sum())
    n_amb = int(test.get("excluded_ambiguous", 0))
    amb_rate = n_amb / (len(yt) + n_amb) if (len(yt) + n_amb) else 0.0
    failures = []
    if min(n_pos, n_neg) < n_min:
        failures.append(f"N_min failed: smallest class has {min(n_pos, n_neg)} < {n_min}")
    if amb_rate > a_max:
        failures.append(f"A_max failed: ambiguous share {amb_rate:.4f} > {a_max}")
    validity = {
        "n_test_positive": n_pos,
        "n_test_negative": n_neg,
        "n_min": n_min,
        "ambiguous_excluded": n_amb,
        "ambiguous_share": amb_rate,
        "a_max": a_max,
        "failures": failures,
    }
    sensitivity = None
    if test_sens is not None:
        ys, gs = np.asarray(test_sens["y"], float), np.asarray(test_sens["groups"])
        text_s = tfidf.transform(test_sens["docs"])
        p_out = _fused_predict(
            dev["output"],
            test_sens["output"],
            [text_dev],
            [text_s],
            y,
            groups,
            [l2_t],
            l2_o,
            k,
            seed,
        )
        p_fus = _fused_predict(
            dev["output"],
            test_sens["output"],
            [text_dev, dev["internal"]],
            [text_s, test_sens["internal"]],
            y,
            groups,
            [l2_t, l2_i],
            l2_o,
            k,
            seed,
        )
        sensitivity = {
            "n_rows": int(len(ys)),
            "n_positive": int(ys.sum()),
            "contrast_output_minus_fused_brier": paired_group_bootstrap(
                ys,
                np.clip(p_out, 1e-6, 1 - 1e-6),
                np.clip(p_fus, 1e-6, 1 - 1e-6),
                gs,
                resamples=resamples,
                seed=seed,
            ),
            "note": "ambiguous verdicts counted as incorrect; does not change the decision",
        }
    decision, reason = decide(primary, controls, sug, failures)
    result = {
        "n_test": int(len(yt)),
        "n_test_positive": n_pos,
        "n_test_groups": int(len(np.unique(gt))),
        "n_dev": int(len(y)),
        "smallest_useful_gain": sug,
        "frozen": frozen,
        "table": table,
        "primary_contrast_output_minus_fused_brier": primary,
        "control_contrasts": controls,
        "secondary_contrasts": secondary,
        "validity": validity,
        "sensitivity_ambiguous_as_incorrect": sensitivity,
        "decision": decision,
        "decision_reason": reason,
        "decision_rule": (
            "inconclusive if N_min or A_max fails; otherwise supported only if the lower bound "
            "of the primary interval exceeds the smallest useful gain and no control interval "
            "(shuffled labels, random features, metadata only) has a lower bound above zero"
        ),
    }
    if return_predictions:
        result["predictions"] = preds  # per-row arrays; never written to a result file
    return result
