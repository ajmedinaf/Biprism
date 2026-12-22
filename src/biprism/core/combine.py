"""The preregistered three-study combination of the H1 Brier contrasts (PRE-H1-004).

Pure standard library. Inputs are only the effects and the 95% percentile interval ends of
each study; the standard error is approximated as (high - low) / 3.92. The pooled controls
are combined the same way. Nothing here reads model outputs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

Z = 1.96
T_CRIT_DF2 = 4.302653  # two-sided 95% t quantile with 2 degrees of freedom (k = 3 only)


class CombineError(ValueError):
    """Raised when the combination is asked for something it was not specified for."""


def se_from_interval(ci_low: float, ci_high: float) -> float:
    if not ci_high > ci_low:
        raise CombineError("interval must have high > low")
    return (ci_high - ci_low) / 3.92


def _chi2_sf(x: float, df: int) -> float | None:
    """Chi-square upper tail for one degree of freedom or an even number of them."""
    if df == 1:
        return math.erfc(math.sqrt(x / 2))
    if df % 2 or df < 2:
        return None
    half = x / 2
    return math.exp(-half) * sum(half**i / math.factorial(i) for i in range(df // 2))


def fixed_effect(effects: list[float], ses: list[float]) -> dict:
    w = [1 / s**2 for s in ses]
    mu = sum(wi * e for wi, e in zip(w, effects, strict=True)) / sum(w)
    se = 1 / math.sqrt(sum(w))
    q = sum(wi * (e - mu) ** 2 for wi, e in zip(w, effects, strict=True))
    df = len(effects) - 1
    i2 = max(0.0, (q - df) / q) * 100 if q > 0 else 0.0
    return {
        "estimate": mu,
        "se": se,
        "ci_low": mu - Z * se,
        "ci_high": mu + Z * se,
        "q": q,
        "df": df,
        "q_p_value": _chi2_sf(q, df),
        "i_squared_percent": i2,
        "weights": w,
    }


def dersimonian_laird(effects: list[float], ses: list[float]) -> dict:
    fe = fixed_effect(effects, ses)
    w = fe["weights"]
    denom = sum(w) - sum(wi**2 for wi in w) / sum(w)
    tau2 = max(0.0, (fe["q"] - fe["df"]) / denom)
    ws = [1 / (s**2 + tau2) for s in ses]
    mu = sum(wi * e for wi, e in zip(ws, effects, strict=True)) / sum(ws)
    se = 1 / math.sqrt(sum(ws))
    out = {"tau2": tau2, "estimate": mu, "se": se, "ci_low": mu - Z * se, "ci_high": mu + Z * se}
    if len(effects) == 3:  # Hartung-Knapp, descriptive only, k = 3 so df = 2
        q_star = sum(wi * (e - mu) ** 2 for wi, e in zip(ws, effects, strict=True)) / 2
        se_hk = math.sqrt(max(1.0, q_star) / sum(ws))
        out["hartung_knapp_descriptive"] = {
            "q_star": q_star,
            "se": se_hk,
            "ci_low": mu - T_CRIT_DF2 * se_hk,
            "ci_high": mu + T_CRIT_DF2 * se_hk,
            "note": "t quantile with 2 df; q* floored at 1; reported only, never used to decide",
        }
    return out


def decide_combined(
    primary: list[tuple[float, float, float]],
    controls: dict[str, list[tuple[float, float, float]]],
    sug: float = 0.01,
    i2_max: float = 50.0,
    study3_valid: bool = True,
) -> dict:
    """``primary``/``controls`` hold (estimate, ci_low, ci_high) per study, in study order.

    supported only if the fixed-effect lower bound and the DerSimonian-Laird lower bound both
    exceed ``sug``, I-squared does not exceed ``i2_max`` and no pooled control has a fixed-effect
    lower bound above zero; if study 3 fails its validity thresholds the result is inconclusive.
    Otherwise 'not_supported_or_inconclusive' when the fixed-effect interval lies below ``sug``
    or contains zero (same wording as the single-study rule), else 'inconclusive'."""
    if len(primary) != 3:
        raise CombineError("the rule is specified for exactly three studies")
    effects = [p[0] for p in primary]
    ses = [se_from_interval(p[1], p[2]) for p in primary]
    fe, dl = fixed_effect(effects, ses), dersimonian_laird(effects, ses)
    pooled_controls = {}
    for name, rows in controls.items():
        c = fixed_effect([r[0] for r in rows], [se_from_interval(r[1], r[2]) for r in rows])
        pooled_controls[name] = {k: c[k] for k in ("estimate", "se", "ci_low", "ci_high")}
    blocking = {n: c["ci_low"] for n, c in pooled_controls.items() if c["ci_low"] > 0}
    conditions = {
        "study3_valid": study3_valid,
        "fixed_effect_lower_above_sug": fe["ci_low"] > sug,
        "random_effects_lower_above_sug": dl["ci_low"] > sug,
        "i_squared_not_strong": fe["i_squared_percent"] <= i2_max,
        "pooled_controls_clear": not blocking,
    }
    if all(conditions.values()):
        decision = "supported"
    elif study3_valid and (fe["ci_high"] < sug or fe["ci_low"] <= 0 <= fe["ci_high"]):
        decision = "not_supported_or_inconclusive"
    else:
        decision = "inconclusive"
    return {
        "studies": [
            {"effect": e, "se": s, "ci_low": p[1], "ci_high": p[2]}
            for e, s, p in zip(effects, ses, primary, strict=True)
        ],
        "fixed_effect": {k: v for k, v in fe.items() if k != "weights"},
        "random_effects_dersimonian_laird": dl,
        "pooled_controls": pooled_controls,
        "conditions": conditions,
        "smallest_useful_gain": sug,
        "i_squared_max_percent": i2_max,
        "decision": decision,
    }


def combine_from_files(prior_path: str | Path, heldout_path: str | Path) -> dict:
    """Studies 1 and 2 come from the recorded-numbers file fixed at the freeze; study 3
    from its ``heldout.json``."""
    prior = json.loads(Path(prior_path).read_text(encoding="utf-8"))
    held = json.loads(Path(heldout_path).read_text(encoding="utf-8"))

    def triple(block):
        return (block["estimate"], block["ci_low"], block["ci_high"])

    primary = [triple(s["primary"]) for s in prior["studies"]]
    primary.append(triple(held["primary_contrast_output_minus_fused_brier"]))
    names = ("shuffled_labels", "random_features", "metadata_only")
    controls = {
        n: [triple(s["controls"][n]) for s in prior["studies"]]
        + [triple(held["control_contrasts"][n])]
        for n in names
    }
    out = decide_combined(
        primary,
        controls,
        sug=float(prior["smallest_useful_gain"]),
        i2_max=float(prior["i_squared_max_percent"]),
        study3_valid=not held["validity"]["failures"],
    )
    out["study3_decision_by_single_study_rule"] = held["decision"]
    return out
