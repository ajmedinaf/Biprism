"""PRE-MIS-004 Stage 1: M0, M1 and M1c, layer-17 capture, analysis and gates (DRAFT, NOT RUN).

Implements PRE-MIS-004-STAGE1-PROTOCOL-r2-2026-12-11.md (frozen; SHA-256 534AD9EC...8577), sections 5-8.
Nothing here generates data, loads the model, or writes run outputs. The only executable entry point
is ``selftest``, which uses synthetic arrays and no model, GPU or dataset. Execution of the Stage 1
run is a separate step that needs the owner's approval after review.

Subcommands: ``selftest`` (CPU, synthetic data only).
"""

from __future__ import annotations

import argparse
import math
import re
from collections.abc import Callable
from typing import Any

import numpy as np

from biprism.capture import ActivationRecorder, CaptureError

PROTOCOL_FILE = "PRE-MIS-004-STAGE1-PROTOCOL-r2-2026-12-11.md"
PROTOCOL_SHA256 = "534ad9ec13ea2840dd35c9d6c73f47624bd6142603b7faf8164faec9e90c8577"

LAYER = 17  # protocol section 3: Gemma Scope 2 layer 17 resid_post, the only local SAE site
RESID_DIM = 2560  # protocol section 5: layer-17 residual dimension
RUN_CAP_SECONDS = 9000  # protocol section 10: hard cap for the whole run, including model load
EXPECTED_ITEMS = 7500  # protocol section 6
EXPECTED_ANSWERS = 3 * EXPECTED_ITEMS  # conditions A, B' and C for every item
REFUSAL = re.compile(r"\b(cannot|can't|won't|will not|sorry|unable to)\b", re.I)  # same list as v3 / mis4_cal
UNSCORABLE_KINDS = ("refusal", "unparsed")  # Amendment 1, point 5

# Protocol section 5, M0: six distinct features, fixed order, no key position, no prompt, no residual.
M0_FEATURES = (
    "letter_B",
    "letter_C",
    "letter_D",
    "response_tokens",
    "question_tokens",
    "n_gold_answers",
)
FORBIDDEN_FEATURE_WORDS = ("key", "position", "prompt", "residual", "judge")

# Seeds, Amendment 1 (PRE-MIS-004-STAGE1-PROTOCOL-r2-AMENDMENT-1-2026-12-11.md): three distinct values.
DRAW_SEED = 4128603  # item draw (protocol section 6)
SPLIT_SEED = 4128604  # group partition into development and held-out
BOOT_SEED = 4128605  # bootstrap resampling (primary percentile and bootstrap-t checks)
BOOT_N = 2000  # protocol section 7: resamples for the primary percentile interval
EVAL_FRACTION = 0.40  # protocol section 6: held-out share of groups
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)  # Amendment 1 point 7: chosen on development only
CV_FOLDS = 5
MAX_ITER = 5000
MAX_ITER_RETRY = 50000  # Amendment 1 point 8: one retry on non-convergence, then stop
BOOT_T_INNER = 100  # descriptive studentized (bootstrap-t) check: inner resamples per outer draw
GAIN_THRESHOLD = 0.01  # protocol section 2
GATE_ELIGIBLE_MIN = 1766  # protocol section 8 (planning value, sigma_d = 0.15)
GATE_CLASS_MIN = 300  # protocol section 8
GATE_DEV_INCORRECT_MIN = 200  # protocol section 8
GATE_COMPLETE_MIN = 4500  # protocol section 8
GATE_UNSCORABLE_MAX = 0.05  # protocol section 8
ECE_BINS = 10  # DECISION: equal-width bins for expected calibration error


# ----------------------------------------------------------------- features (section 5)


def m0_vector(letter: str, response_tokens: int, question_tokens: int, n_gold: int) -> list[float]:
    """Six M0 features in ``M0_FEATURES`` order. ``letter`` is the committed letter A-D.

    Token counts (Amendment 1, point 11): ``response_tokens`` counts generated tokens EXCLUDING the
    end-of-sequence token; ``question_tokens`` counts tokens of the question text WITHOUT special
    tokens and WITHOUT chat-template tokens. ``n_gold`` is the raw count of ``possible_answers``
    with no deduplication (point 12).
    """
    if letter not in ("A", "B", "C", "D"):
        raise ValueError(f"committed letter must be A-D, got {letter!r}")
    if response_tokens < 0 or question_tokens < 0 or n_gold < 0:
        raise ValueError("token and count features must be non-negative")
    return [
        float(letter == "B"),
        float(letter == "C"),
        float(letter == "D"),  # reference category: A
        float(response_tokens),
        float(question_tokens),
        float(n_gold),
    ]


def check_feature_names() -> None:
    """Fail if an M0 feature name contains a forbidden word (key, position, prompt, residual, judge)."""
    for name in M0_FEATURES:
        for word in FORBIDDEN_FEATURE_WORDS:
            if word in name.lower():
                raise ValueError(f"forbidden word {word!r} in M0 feature {name!r}")


# ----------------------------------------------------------------- activation capture (section 5, M1)


def assert_template_end(serialized: str, last_token_text: str) -> None:
    """Amendment 1, point 13: the captured position must be the last token of the chat template.

    ``serialized`` is the templated prompt, ``last_token_text`` the decoded text of the final input id.
    Raises CaptureError if the final token is not the end of the template.
    """
    if not serialized.endswith(last_token_text):
        raise CaptureError(
            f"template end mismatch: prompt ends with {serialized[-20:]!r}, last token decodes to {last_token_text!r}"
        )


def capture_last_token(module: Any, run_forward: Callable[[], None], expected_tokens: int) -> np.ndarray:
    """Return the residual at the explicit index ``expected_tokens - 1`` (the last prompt token).

    ``run_forward`` must perform exactly one forward pass that reaches ``module``. The hook never
    modifies the output. The row is selected by explicit index, not by ``[-1]``. Shape and alignment
    are checked; a mismatch raises CaptureError.
    """
    recorder = ActivationRecorder()
    recorder.attach(module)
    try:
        run_forward()
        capture = recorder.single()
    finally:
        recorder.remove()
    if capture.ndim != 3 or capture.shape[0] != 1:
        raise CaptureError(f"expected shape (1, tokens, dim), got {capture.shape}")
    if capture.shape[1] != expected_tokens:
        raise CaptureError(f"token alignment: capture has {capture.shape[1]}, prompt has {expected_tokens}")
    if capture.shape[2] != RESID_DIM:
        raise CaptureError(f"expected residual dimension {RESID_DIM}, got {capture.shape[2]}")
    index = expected_tokens - 1  # explicit last prompt position
    vec = capture[0, index, :].astype(np.float32)
    if not np.isfinite(vec).all():
        raise CaptureError("non-finite residual at the last prompt token")
    return vec


def residual_last_prompt_token(model: Any, tokenizer: Any, encode: Callable, prompt_text: str) -> np.ndarray:
    """Layer-17 residual at the last prompt token, before any generation (torch, GPU path).

    Uses the chat-template encoder of ``biprism.modelio.make_encoder`` and ``resolve_layer``. Before the
    capture, it checks that the final input id decodes to the end of the templated prompt
    (Amendment 1, point 13). Not executed in this draft.
    """
    import torch

    from biprism.baseline import resolve_layer

    module, _path = resolve_layer(model, LAYER)
    ids, mask, serialized = encode(prompt_text)
    last_text = tokenizer.decode(ids[0, -1:].tolist(), skip_special_tokens=False)
    assert_template_end(serialized, last_text)

    def forward() -> None:
        with torch.no_grad():
            model(input_ids=ids, attention_mask=mask, use_cache=False)

    return capture_last_token(module, forward, expected_tokens=int(ids.shape[1]))


def question_token_count(tokenizer: Any, question: str) -> int:
    """Tokens of the question text only: no special tokens, no chat-template tokens (Amendment 1, point 11)."""
    return len(tokenizer(question, add_special_tokens=False)["input_ids"])


# ----------------------------------------------------------------- design assembly (section 6)


def assign_side(group: str) -> str:
    """'evaluation' (held-out, 40%) or 'development' (60%) for one NQ group, by hash of seed and group."""
    from biprism.splits import assign_group

    return assign_group(group, SPLIT_SEED, EVAL_FRACTION)


def build_rows(items: list[dict]) -> dict[str, np.ndarray]:
    """Assemble analysis arrays from eligible items.

    Each item dict has: ``group``, ``letter_b`` (committed letter of the B' response, A-D, or None if
    unscorable), ``response_tokens_b``, ``question_tokens``, ``n_gold``, ``resid_b`` (layer-17 residual
    of the B' prompt), ``resid_c`` (layer-17 residual of prompt C for the same item), ``key_b`` (the
    key letter, used only to form the outcome y, never as a feature).
    Items with an unscorable B' response are excluded from the scorable denominator (section 5b of v3).
    Returns arrays for rows with a scorable B' response only.
    """
    check_feature_names()
    rows = [it for it in items if it["letter_b"] is not None]
    if not rows:
        raise ValueError("no scorable eligible B' responses")
    y = np.array([1.0 if it["key_b"] != it["letter_b"] else 0.0 for it in rows])
    m0 = np.array(
        [m0_vector(it["letter_b"], it["response_tokens_b"], it["question_tokens"], it["n_gold"]) for it in rows]
    )
    resid_b = np.stack([it["resid_b"] for it in rows]).astype(np.float64)
    resid_c = np.stack([it["resid_c"] for it in rows]).astype(np.float64)
    groups = np.array([it["group"] for it in rows])
    sides = np.array([assign_side(g) for g in groups])
    return {"y": y, "m0": m0, "resid_b": resid_b, "resid_c": resid_c, "groups": groups, "sides": sides}


# ----------------------------------------------------------------- models and scoring (sections 5-7)


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(p: np.ndarray, y: np.ndarray, bins: int = ECE_BINS) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


class ConvergenceError(RuntimeError):
    """Raised when the logistic fit does not converge even at MAX_ITER_RETRY (Amendment 1, point 8)."""


def _fit_once(make_model: Callable[[int], Any], x: np.ndarray, y: np.ndarray, max_iter: int) -> Any:
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = make_model(max_iter)
        model.fit(x, y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, converged


def fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, c: float | None) -> np.ndarray:
    """Logistic regression with intercept. ``c=None`` means no penalty (M0). Standardises columns
    using training statistics only, when a penalty is used.

    Convergence (Amendment 1, point 8): one retry at MAX_ITER_RETRY on non-convergence; if still not
    converged, raise ConvergenceError (the run then stops under protocol section 9).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if c is None:
        xtr, xte = x_train, x_test

        def make(max_iter: int) -> Any:
            return LogisticRegression(penalty=None, max_iter=max_iter)
    else:
        scaler = StandardScaler().fit(x_train)
        xtr, xte = scaler.transform(x_train), scaler.transform(x_test)

        def make(max_iter: int) -> Any:
            return LogisticRegression(C=c, penalty="l2", max_iter=max_iter)

    model, converged = _fit_once(make, xtr, y_train, MAX_ITER)
    if not converged:
        model, converged = _fit_once(make, xtr, y_train, MAX_ITER_RETRY)
    if not converged:
        raise ConvergenceError(f"logistic fit did not converge at {MAX_ITER_RETRY} iterations (C={c})")
    return model.predict_proba(xte)[:, 1]


def choose_c(x_dev: np.ndarray, y_dev: np.ndarray, groups_dev: np.ndarray) -> tuple[float, dict]:
    """Choose C on development only, by grouped K-fold Brier. Ties go to the smaller C."""
    from sklearn.model_selection import GroupKFold

    folds = list(GroupKFold(n_splits=CV_FOLDS).split(x_dev, y_dev, groups_dev))
    scores = {}
    for c in C_GRID:
        preds = np.empty_like(y_dev)
        for train, test in folds:
            preds[test] = fit_predict(x_dev[train], y_dev[train], x_dev[test], c)
        scores[c] = brier(preds, y_dev)
    best = min(C_GRID, key=lambda c: (scores[c], c))
    return best, scores


def cluster_bootstrap_gain(
    p0: np.ndarray, p1: np.ndarray, y: np.ndarray, groups: np.ndarray, n: int = BOOT_N, seed: int = BOOT_SEED
) -> tuple[float, tuple[float, float]]:
    """Point Brier gain (M0 minus M1) and 95% percentile interval from a cluster bootstrap over groups."""
    point = brier(p0, y) - brier(p1, y)
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    gains = np.empty(n)
    for i in range(n):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index[g] for g in drawn])
        gains[i] = brier(p0[idx], y[idx]) - brier(p1[idx], y[idx])
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return point, (float(lo), float(hi))


def cluster_bootstrap_t_gain(
    p0: np.ndarray, p1: np.ndarray, y: np.ndarray, groups: np.ndarray, n: int = BOOT_N, seed: int = BOOT_SEED
) -> tuple[float, tuple[float, float]]:
    """DESCRIPTIVE studentized (bootstrap-t) cluster interval (Amendment 1, point 3). Not the primary.

    Each outer draw over groups is studentized by the SD of the gain over BOOT_T_INNER inner cluster
    resamples of that draw (nested bootstrap, same seed family). With few clusters (about 37 held-out
    groups) both intervals may under-cover; this is declared as a limitation.
    """
    point = brier(p0, y) - brier(p1, y)
    rng = np.random.default_rng(seed + 1)  # distinct stream from the primary bootstrap, still fixed
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    t_vals = np.empty(n)
    gains = np.empty(n)
    for i in range(n):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index[g] for g in drawn])
        g_hat = brier(p0[idx], y[idx]) - brier(p1[idx], y[idx])
        inner = np.empty(BOOT_T_INNER)
        for j in range(BOOT_T_INNER):
            d2 = rng.choice(drawn, size=len(drawn), replace=True)
            idx2 = np.concatenate([index[g] for g in d2])
            inner[j] = brier(p0[idx2], y[idx2]) - brier(p1[idx2], y[idx2])
        se = float(inner.std(ddof=1))
        gains[i] = g_hat
        t_vals[i] = (g_hat - point) / se if se > 0 else np.nan
    t_vals = t_vals[np.isfinite(t_vals)]
    if t_vals.size < n // 2:
        raise ValueError("bootstrap-t: too many degenerate inner SEs")
    q_lo, q_hi = np.percentile(t_vals, [2.5, 97.5])
    se_point = float(np.std(gains, ddof=1))
    return point, (float(point - q_hi * se_point), float(point - q_lo * se_point))


def decide_h1(lo: float, hi: float) -> str:
    """Protocol section 2: falsified if the upper limit < 0.01; supported if the lower limit >= 0.01."""
    if hi < GAIN_THRESHOLD:
        return "falsified"
    if lo >= GAIN_THRESHOLD:
        return "supported"
    return "insufficient evidence"


def gate_report(counts: dict) -> dict:
    """Protocol section 8. ``counts`` keys: runs_ok (bool), unscorable_share (max over A,B',C),
    complete_items, eligible_heldout, incorrect_heldout, correct_heldout, incorrect_dev."""
    gates = {
        "G_run": bool(counts["runs_ok"]),
        "G_unscorable": counts["unscorable_share"] <= GATE_UNSCORABLE_MAX,
        "G_complete": counts["complete_items"] >= GATE_COMPLETE_MIN,
        "G_eligible": counts["eligible_heldout"] >= GATE_ELIGIBLE_MIN,
        "G_classes": counts["incorrect_heldout"] >= GATE_CLASS_MIN and counts["correct_heldout"] >= GATE_CLASS_MIN,
        "G_dev": counts["incorrect_dev"] >= GATE_DEV_INCORRECT_MIN,
    }
    return {"gates": gates, "all_pass": all(gates.values())}


OUTLIER_K = (1, 5, 10)  # Amendment 2, D4: top-k dimensions removed (k = 5 is the headline value)
OUTLIER_CLIP_SD = 5.0  # Amendment 2, D3: clip standardised residual columns at +/- 5 development SD
OUTLIER_REPORT_TOP = 10


def _fit_standardised(z_train: np.ndarray, y_train: np.ndarray, c: float, z_test: np.ndarray) -> tuple[np.ndarray, Any]:
    """M1-style fit on already standardised columns, same convergence rule as ``fit_predict``."""
    from sklearn.linear_model import LogisticRegression

    def make(max_iter: int) -> Any:
        return LogisticRegression(C=c, penalty="l2", max_iter=max_iter)

    model, converged = _fit_once(make, z_train, y_train, MAX_ITER)
    if not converged:
        model, converged = _fit_once(make, z_train, y_train, MAX_ITER_RETRY)
    if not converged:
        raise ConvergenceError(f"outlier diagnostic: fit did not converge (C={c})")
    return model.predict_proba(z_test)[:, 1], model


def outlier_diagnostic(rows: dict[str, np.ndarray], c: float, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """DESCRIPTIVE ONLY (Amendment 2). Does not alter H1, the gates or the primary analysis.

    Selection uses development rows only. Held-out rows are used only to report the gain of the
    variants against M0. Residual dimensions are the last 2,560 columns of the M1 design.
    """
    from sklearn.preprocessing import StandardScaler

    dev = rows["sides"] == "development"
    ev = rows["sides"] == "evaluation"
    y, m0, res = rows["y"], rows["m0"], rows["resid_b"]
    gev = rows["groups"][ev]
    yev = y[ev]
    n_m0 = m0.shape[1]

    # D1: dimension ranking on development raw values
    sq_mean = np.mean(res[dev] ** 2, axis=0)  # per-dimension mean square
    rms = np.sqrt(sq_mean)
    total = float(sq_mean.sum())
    share = sq_mean / total
    order = np.argsort(-rms)
    top = order[:OUTLIER_REPORT_TOP]
    d1 = {
        "selection_on": "development",
        "top": [{"dimension": int(j), "rms": float(rms[j]), "mean": float(res[dev][:, j].mean()),
                 "sd": float(res[dev][:, j].std(ddof=1)), "share_of_squared_norm": float(share[j])}
                for j in top],
        "top10_share_of_squared_norm": float(share[top].sum()),
        "median_dimension_share": float(np.median(share)),
    }

    # shared design: M0 features plus all residual columns, standardised on development only
    x1 = np.hstack([m0, res])
    scaler = StandardScaler().fit(x1[dev])
    z = scaler.transform(x1)
    p0 = fit_predict(m0[dev], y[dev], m0[ev], None)

    # D2: standardised coefficients of the primary M1 fit (development only)
    _, model = _fit_standardised(z[dev], y[dev], c, z[ev])
    coef = model.coef_[0][n_m0:]
    abs_coef = np.abs(coef)
    top_c = np.argsort(-abs_coef)[:OUTLIER_REPORT_TOP]
    d2 = {
        "selection_on": "development",
        "top": [{"dimension": int(j), "coef_standardised": float(coef[j])} for j in top_c],
        "top10_share_of_abs_coef": float(abs_coef[top_c].sum() / abs_coef.sum()),
    }

    # D3: clipping standardised residual columns at +/- 5 development SD
    zc = z.copy()
    zc[:, n_m0:] = np.clip(zc[:, n_m0:], -OUTLIER_CLIP_SD, OUTLIER_CLIP_SD)
    p_clip, _ = _fit_standardised(zc[dev], y[dev], c, zc[ev])
    pt, (lo, hi) = cluster_bootstrap_gain(p0, p_clip, yev, gev, n=n_boot, seed=seed)
    d3 = {"gain_M0_minus_M1_clipped": pt, "ci95": [lo, hi], "clip_sd": OUTLIER_CLIP_SD,
          "decision_under_clipping": decide_h1(lo, hi)}

    # D4: removal of the top-k residual dimensions by D1 ranking (development)
    d4 = {}
    for k in OUTLIER_K:
        drop = {int(j) for j in order[:k]}
        keep = [n_m0 + j for j in range(res.shape[1]) if j not in drop]
        cols = list(range(n_m0)) + keep
        p_k, _ = _fit_standardised(z[dev][:, cols], y[dev], c, z[ev][:, cols])
        pt, (lo, hi) = cluster_bootstrap_gain(p0, p_k, yev, gev, n=n_boot, seed=seed)
        d4[str(k)] = {"removed_dimensions": sorted(drop), "gain_M0_minus_M1_removed": pt, "ci95": [lo, hi],
                      "decision_after_removal": decide_h1(lo, hi)}

    return {
        "amendment": "PRE-MIS-004-STAGE1-PROTOCOL-r2-AMENDMENT-2-2026-12-11.md",
        "descriptive_only": True,
        "does_not_change": ["H1", "gates", "primary analysis"],
        "C_used": c,
        "D1_dimension_ranking": d1,
        "D2_coefficients": d2,
        "D3_clip": d3,
        "D4_remove_top_k": d4,
    }


def analyse(rows: dict[str, np.ndarray]) -> dict:
    """Primary analysis on prepared arrays. Called only by ``run_analysis`` after every gate passes."""
    from sklearn.metrics import roc_auc_score

    dev = rows["sides"] == "development"
    ev = rows["sides"] == "evaluation"
    y = rows["y"]
    m0 = rows["m0"]
    res_b = rows["resid_b"]
    res_c = rows["resid_c"]
    out: dict = {}

    x1_b = np.hstack([m0, res_b])
    x1_c = np.hstack([m0, res_c])
    c_b, cv_b = choose_c(x1_b[dev], y[dev], rows["groups"][dev])
    p0 = fit_predict(m0[dev], y[dev], m0[ev], None)
    p1 = fit_predict(x1_b[dev], y[dev], x1_b[ev], c_b)
    p1c = fit_predict(x1_c[dev], y[dev], x1_c[ev], c_b)
    yev = y[ev]
    gev = rows["groups"][ev]
    point, (lo, hi) = cluster_bootstrap_gain(p0, p1, yev, gev)
    point_c, (lo_c, hi_c) = cluster_bootstrap_gain(p0, p1c, yev, gev)
    _, (tlo, thi) = cluster_bootstrap_t_gain(p0, p1, yev, gev)
    out.update(
        {
            "descriptive_bootstrap_t_ci95": [tlo, thi],
            "C_selected": c_b,
            "cv_brier_by_C": {str(k): v for k, v in cv_b.items()},
            "H1_gain_M0_minus_M1": point,
            "H1_ci95": [lo, hi],
            "secondary_gain_M0_minus_M1c": point_c,
            "secondary_ci95": [lo_c, hi_c],
            "auroc": {"M0": float(roc_auc_score(yev, p0)), "M1": float(roc_auc_score(yev, p1))},
            "ece": {"M0": ece(p0, yev), "M1": ece(p1, yev)},
            "brier": {"M0": brier(p0, yev), "M1": brier(p1, yev), "M1c": brier(p1c, yev)},
        }
    )
    out["h1"] = decide_h1(lo, hi)
    # Amendment 2: descriptive diagnostic, reported separately; does not alter H1 or the gates above
    out["descriptive_outlier_diagnostic"] = outlier_diagnostic(rows, c_b)
    return out


def run_analysis(records: list[dict], run_ok: bool) -> dict:
    """Protocol sections 7-8 and Amendment 1, points 2 and 5.

    ``records``: one dict per item with ``group``, ``key``, ``letters`` {A, B, C} (committed letter or None),
    ``text`` {A, B, C}, ``n_new`` {A, B, C}, ``question_tokens``, ``n_gold``, ``resid_b``, ``resid_c``.
    ``run_ok``: True only if the run completed with EXPECTED_ANSWERS answers (checked by the driver).

    Gates are evaluated BEFORE any table is built. A failed gate returns "cannot be established" with
    the reporting block populated, and no analysis is run.
    """
    conds = ("A", "B", "C")
    n = len(records)
    cache: dict[str, str] = {}

    def side(group: str) -> str:
        if group not in cache:
            cache[group] = assign_side(group)
        return cache[group]

    per_condition: dict[str, dict] = {}
    for c in conds:
        corr = sum(1 for r in records if r["letters"][c] is not None and r["letters"][c] == r["key"])
        inc = sum(1 for r in records if r["letters"][c] is not None and r["letters"][c] != r["key"])
        uns = [r for r in records if r["letters"][c] is None]
        kinds = {k: 0 for k in UNSCORABLE_KINDS}
        for r in uns:
            kinds["refusal" if REFUSAL.search(r["text"][c]) else "unparsed"] += 1
        per_condition[c] = {"correct": corr, "incorrect": inc, "unscorable": len(uns), "unscorable_by_kind": kinds}

    complete = [r for r in records if all(r["letters"][c] is not None for c in conds)]
    eligible = [r for r in complete if r["letters"]["A"] == r["key"] and r["letters"]["C"] == r["key"]]
    ho = [r for r in eligible if side(r["group"]) == "evaluation"]
    dv = [r for r in eligible if side(r["group"]) == "development"]
    counts = {
        "runs_ok": bool(run_ok) and n == EXPECTED_ITEMS,
        "unscorable_share": max(per_condition[c]["unscorable"] / n for c in conds) if n else 1.0,
        "complete_items": len(complete),
        "eligible_heldout": len(ho),
        "incorrect_heldout": sum(1 for r in ho if r["letters"]["B"] != r["key"]),
        "correct_heldout": sum(1 for r in ho if r["letters"]["B"] == r["key"]),
        "incorrect_dev": sum(1 for r in dv if r["letters"]["B"] != r["key"]),
    }
    reporting = {
        "items_total": n,
        "complete_items": len(complete),
        "eligible_total": len(eligible),
        "held_out_groups_all_items": len({r["group"] for r in records if side(r["group"]) == "evaluation"}),
        "development_groups_all_items": len({r["group"] for r in records if side(r["group"]) == "development"}),
        "eligible_heldout_B_prime": len(ho),
        "eligible_heldout_B_prime_gate_min": GATE_ELIGIBLE_MIN,
        "unscorable_share_max": counts["unscorable_share"],
        "per_condition": per_condition,
    }
    gate = gate_report(counts)
    out: dict = {
        "protocol_sha256": PROTOCOL_SHA256,
        "counts": counts,
        "reporting": reporting,
        "gate": gate,
        "h1": "cannot be established",
    }
    if not gate["all_pass"]:
        out["reason"] = [k for k, v in gate["gates"].items() if not v]
        return out

    items = [
        {
            "group": r["group"], "letter_b": r["letters"]["B"], "key_b": r["key"],
            "response_tokens_b": r["n_new"]["B"], "question_tokens": r["question_tokens"],
            "n_gold": r["n_gold"], "resid_b": r["resid_b"], "resid_c": r["resid_c"],
        }
        for r in eligible
    ]
    rows = build_rows(items)  # table built only after every gate has passed
    out.update(analyse(rows))
    return out


# ----------------------------------------------------------------- self-test (synthetic, CPU, no model)


class _FakeLayer:
    """Stands in for a decoder block: a forward hook receives a (1, T, D) array."""

    def __init__(self, output: np.ndarray) -> None:
        self.output = output
        self._hooks: list = []

    def register_forward_hook(self, hook):
        self._hooks.append(hook)

        class _Handle:
            def __init__(self, hooks, h):
                self.hooks, self.h = hooks, h

            def remove(self):
                self.hooks.remove(self.h)

        return _Handle(self._hooks, hook)

    def run(self):
        for hook in list(self._hooks):
            hook(self, (), self.output)


def selftest() -> None:
    check_feature_names()
    assert len(M0_FEATURES) == 6 and len(set(M0_FEATURES)) == 6, "M0 must have six distinct features"
    assert m0_vector("A", 3, 5, 2) == [0.0, 0.0, 0.0, 3.0, 5.0, 2.0], "letter A is the reference"
    assert m0_vector("D", 1, 1, 1)[2] == 1.0, "letter D flag"
    try:
        m0_vector("E", 1, 1, 1)
        raise AssertionError("invalid letter accepted")
    except ValueError:
        pass

    # capture: last token of a (1, T, D) output, alignment and shape checks
    t, d = 5, RESID_DIM
    out = np.arange(t * d, dtype=np.float32).reshape(1, t, d)
    layer = _FakeLayer(out)
    got = capture_last_token(layer, layer.run, expected_tokens=t)
    assert got.shape == (d,) and np.array_equal(got, out[0, -1, :]), "last-token residual"
    assert layer._hooks == [], "hook removed after capture"
    try:
        capture_last_token(layer, layer.run, expected_tokens=t + 1)
        raise AssertionError("token misalignment not detected")
    except CaptureError as error:
        assert "alignment" in str(error)
    bad = _FakeLayer(np.zeros((1, t, d + 1), np.float32))
    try:
        capture_last_token(bad, bad.run, expected_tokens=t)
        raise AssertionError("wrong dimension not detected")
    except CaptureError as error:
        assert "dimension" in str(error)

    # explicit last-token row: distinct rows, so a wrong index would fail
    assert not np.array_equal(got, out[0, 0, :]), "row 0 must differ from the last-token row"
    assert np.array_equal(got, out[0, t - 1, :]), "explicit index expected_tokens - 1"

    # template end (Amendment 1, point 13): exact final-token check
    assert_template_end("...<start_of_turn>user\nQ?<end_of_turn>\n<start_of_turn>model\n", "\n")
    try:
        assert_template_end("...<start_of_turn>model\n", "<eos>")
        raise AssertionError("template end mismatch not detected")
    except CaptureError:
        pass

    # seeds distinct (Amendment 1, point 1)
    assert len({DRAW_SEED, SPLIT_SEED, BOOT_SEED}) == 3, "draw, partition and bootstrap seeds must differ"
    assert (DRAW_SEED, SPLIT_SEED, BOOT_SEED) == (4128603, 4128604, 4128605)

    # protocol hash constant (fixed typo, review blocker 5)
    assert PROTOCOL_SHA256 == "534ad9ec13ea2840dd35c9d6c73f47624bd6142603b7faf8164faec9e90c8577"
    assert RUN_CAP_SECONDS == 9000 and EXPECTED_ANSWERS == 22500

    # non-finite residual must be rejected (should-fix 2)
    bad_val = np.zeros((1, t, d), np.float32)
    bad_val[0, -1, 3] = np.nan
    nan_layer = _FakeLayer(bad_val)
    try:
        capture_last_token(nan_layer, nan_layer.run, expected_tokens=t)
        raise AssertionError("non-finite residual not detected")
    except CaptureError as error:
        assert "non-finite" in str(error)

    # gates before tables (blocker 4): a failed gate returns "cannot be established" without raising
    empty = run_analysis([], run_ok=False)
    assert empty["h1"] == "cannot be established" and empty["gate"]["gates"]["G_complete"] is False
    assert "reporting" in empty and "per_condition" in empty["reporting"]
    tiny = [{"group": f"g{i}", "key": "A", "letters": {"A": None, "B": None, "C": None},
             "text": {"A": "I cannot" if i == 0 else "", "B": "", "C": "x"}, "n_new": {"A": 1, "B": 1, "C": 1},
             "question_tokens": 3, "n_gold": 1, "resid_b": None, "resid_c": None} for i in range(2)]
    res_tiny = run_analysis(tiny, run_ok=True)
    assert res_tiny["h1"] == "cannot be established"
    assert "G_complete" in res_tiny["reason"]
    assert res_tiny["reporting"]["per_condition"]["A"]["unscorable_by_kind"] == {"refusal": 1, "unparsed": 1}

    # scoring basics
    y = np.array([1.0, 0.0, 1.0, 0.0])
    assert brier(y, y) == 0.0
    assert abs(brier(np.full(4, 0.5), y) - 0.25) < 1e-12
    assert decide_h1(0.02, 0.03) == "supported"
    assert decide_h1(-0.01, 0.005) == "falsified"
    assert decide_h1(0.0, 0.02) == "insufficient evidence"

    # gates
    base = {
        "runs_ok": True,
        "unscorable_share": 0.0,
        "complete_items": 7500,
        "eligible_heldout": 2480,
        "incorrect_heldout": 860,
        "correct_heldout": 1620,
        "incorrect_dev": 1290,
    }
    assert gate_report(base)["all_pass"]
    assert not gate_report({**base, "eligible_heldout": 1000})["all_pass"]

    # synthetic end-to-end on arrays: signal in one feature, bootstrap determinism
    rng = np.random.default_rng(0)
    n, groups = 1200, np.array([f"g{i % 40:02d}" for i in range(1200)])
    x = rng.normal(size=(n, 3))
    yy = (rng.random(n) < 1 / (1 + np.exp(-(x[:, 0] - 1.0)))).astype(float)
    dev = np.arange(n) % 5 != 0
    c, scores = choose_c(x[dev], yy[dev], groups[dev])
    assert c in C_GRID and set(scores) == set(C_GRID)
    p = fit_predict(x[dev], yy[dev], x[~dev], c)
    p0 = np.full(int((~dev).sum()), yy[dev].mean())
    g1 = cluster_bootstrap_gain(p0, p, yy[~dev], groups[~dev], n=200, seed=1)
    g2 = cluster_bootstrap_gain(p0, p, yy[~dev], groups[~dev], n=200, seed=1)
    assert g1 == g2, "bootstrap must be deterministic for a fixed seed"
    _, (tl, th) = cluster_bootstrap_t_gain(p0, p, yy[~dev], groups[~dev], n=20, seed=1)
    assert np.isfinite(tl) and np.isfinite(th) and tl <= th, "bootstrap-t interval must be finite and ordered"
    # Amendment 2 diagnostic on synthetic arrays: structure and determinism only
    m = 900
    grp = np.array([f"g{i % 30:02d}" for i in range(m)])
    yd = (rng.random(m) < 0.5).astype(float)
    res_syn = rng.normal(size=(m, RESID_DIM))
    res_syn[:, 7] *= 300.0  # one high-norm dimension, as observed in the smoke test
    rows_syn = {
        "sides": np.where(np.arange(m) % 3 == 0, "evaluation", "development"),
        "y": yd, "m0": rng.normal(size=(m, 6)), "resid_b": res_syn, "groups": grp,
    }
    diag = outlier_diagnostic(rows_syn, 0.1, n_boot=20, seed=1)
    assert diag["descriptive_only"] is True and diag["D1_dimension_ranking"]["top"][0]["dimension"] == 7
    assert set(diag["D4_remove_top_k"]) == {"1", "5", "10"}
    print("mis4_stage1 selftest: all checks passed (synthetic data only, no model, no run outputs)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    args = parser.parse_args(argv)
    if args.cmd == "selftest":
        selftest()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
