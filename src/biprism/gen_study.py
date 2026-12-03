"""PRE-GEN-001: layer rule, ablation rule, predictive summaries and conclusion wording.

numpy only, no model. The note ``docs/preregistration/PRE-GEN-001.md`` is the authority;
``configs/gen_study_1.toml`` mirrors its parameters. The steering rule of PRE-CAUSAL-001
(``causal_study.evaluate_study``) is reused as it is, with a configuration per model and per
layer set; this module adds what is new: the depth rule, mean ablation (G-N), the share of the
gain recovered from the question state (G-S), the judge concordance (G-J) and the pre-written
wording of the conclusions (section 9 of the note).
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import numpy as np

from biprism import causal_study as cs

DEPTHS = (0.25, 0.38, 0.50, 0.62, 0.75, 0.88)
PRIMARY_DEPTH = 0.50
CAUSAL_DEPTHS = (0.38, 0.50, 0.62)
EXTENSION_DEPTHS = (0.25, 0.75, 0.88)
ABLATE_CONTROLS = 3


class GenStudyError(ValueError):
    """Raised for an invalid study configuration or input."""


# ---------------------------------------------------------------- layer rule


def layer_for_depth(n_layers: int, depth: float) -> int:
    """Nearest integer to ``depth * n_layers``, ties upward (section 3 of the note)."""
    if n_layers <= 0:
        raise GenStudyError("n_layers must be positive")
    return int(math.floor(depth * n_layers + 0.5 + 1e-9))


def layers_for(n_layers: int, depths: tuple[float, ...]) -> list[int]:
    return [layer_for_depth(n_layers, d) for d in depths]


def load_gen_config(path: str | Path) -> dict:
    """Read the study TOML, check the fields the code relies on and the layer rule."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    for table in ("study", "models", "analysis", "side_effects", "audit", "judge"):
        if table not in data:
            raise GenStudyError(f"missing table [{table}]")
    for name, model in data["models"].items():
        for key in ("hf_id", "n_layers", "layers", "causal_layers", "primary_layer", "role"):
            if key not in model:
                raise GenStudyError(f"missing models.{name}.{key}")
        n = model["n_layers"]
        if model["layers"] != layers_for(n, DEPTHS):
            raise GenStudyError(f"{name}: layers do not follow the depth rule")
        if model["causal_layers"] != layers_for(n, CAUSAL_DEPTHS):
            raise GenStudyError(f"{name}: causal layers do not follow the depth rule")
        if model["primary_layer"] != layer_for_depth(n, PRIMARY_DEPTH):
            raise GenStudyError(f"{name}: primary layer does not follow the depth rule")
        if "extension_layers" in model and model["extension_layers"] != layers_for(
            n, EXTENSION_DEPTHS
        ):
            raise GenStudyError(f"{name}: extension layers do not follow the depth rule")
    a = data["analysis"]
    for key in ("tau", "tau_predictive", "alpha_familywise", "bootstrap_resamples"):
        if key not in a:
            raise GenStudyError(f"missing analysis.{key}")
    return data


def steering_config(cfg: dict, model: str, layers: list[int], alpha: float) -> dict:
    """The PRE-CAUSAL-001 configuration of one steering family of this study.

    ``evaluate_study`` reads ``study.layers``, ``intervention.alpha`` and ``n_targets``; the
    rest comes from this study's tables, which carry the same keys."""
    out = {
        "study": {
            "layers": layers,
            "families": cfg["study"]["families"],
            "n_study": cfg["study"]["n_study"],
            "draw_seed": cfg["study"]["draw_seed"],
            "max_new_tokens": cfg["study"]["max_new_tokens"],
        },
        "directions": cfg["directions"],
        "intervention": {"alpha": alpha, "noop_alpha": 0.0},
        "analysis": {
            **cfg["analysis"],
            "n_targets": len(layers) * len(cfg["study"]["families"]),
        },
        "side_effects": cfg["side_effects"],
        "audit": cfg["audit"],
    }
    out["analysis"].setdefault("alpha_familywise", 0.05)
    out["model"] = model
    return out


# ---------------------------------------------------------------- ambiguity between 5% and 10%

STEER_LABEL_CLASS = {"positive": "beyond_up", "reversed": "beyond_down", "negative": "negative"}
ABLATION_LABEL_CLASS = {"positive": "beyond_down", "reversed": "beyond_up", "negative": "negative"}


def interval_class(iv: dict, tau: float) -> str:
    """Where an interval of D or A sits against tau (family-wise bounds for the two sides)."""
    if iv["lo95"] > -tau and iv["hi95"] < tau:
        return "negative"
    if iv["lo_fw"] > tau:
        return "beyond_up"
    if iv["hi_fw"] < -tau:
        return "beyond_down"
    return "inconclusive"


def soft_ambiguity(
    label: str, reason: str, share: float, soft: float, sens: dict, tau: float, mapping: dict
) -> tuple[str, str]:
    """Between ``soft`` and the hard limit a decision stands only if the interval computed with
    ambiguous verdicts counted as incorrect leads to the same decision; otherwise inconclusive."""
    if label not in mapping or share <= soft:
        return label, reason
    if interval_class(sens, tau) != mapping[label]:
        return (
            "inconclusive",
            f"ambiguous share {share:.3f} above {soft}: the decision does not hold with "
            "ambiguous counted as incorrect",
        )
    return label, reason


# ---------------------------------------------------------------- ablation (G-N)


def ablation_conditions(cfg: dict, target: str, with_controls: bool = False) -> list[dict]:
    """The mean-ablation condition of a target; optionally its three random ablations."""
    out = [
        {
            "name": f"{target}_ablate",
            "target": target,
            "dir": "target",
            "alpha": 0.0,
            "mode": "ablate",
        }
    ]
    if with_controls:
        out += [
            {
                "name": f"{target}_ablate_random{i}",
                "target": target,
                "dir": f"random{i}",
                "alpha": 0.0,
                "mode": "ablate",
            }
            for i in range(1, ABLATE_CONTROLS + 1)
        ]
    return out


def primary_ablation_conditions(cfg: dict) -> list[dict]:
    """The six original targets, one ablation each (no-op comes from CAUSAL-1)."""
    out: list[dict] = []
    for layer, fam in cs.target_keys(cfg):
        out += ablation_conditions(cfg, cs.target_name(layer, fam))
    return out


def decide_ablation(
    a: dict,
    validity_problems: list[str],
    side_problems: list[str],
    controls: dict | None,
    tau: float,
) -> tuple[str, str]:
    """Label of one ablation target (section 8 of the note).

    ``a`` is the interval of A = accuracy(ablated) - accuracy(no-op). ``controls`` holds the
    pooled random ablations: ``{"a": interval of their A, "diff": interval of A(target) - A}``.
    """
    if validity_problems:
        return "inconclusive", "validity: " + "; ".join(validity_problems)
    if a["lo95"] > -tau and a["hi95"] < tau:
        return "negative", f"the 95% interval of A lies inside (-{tau}, {tau})"
    if a["hi_fw"] < -tau:
        label = "positive"
    elif a["lo_fw"] > tau:
        label = "reversed"
    else:
        return "inconclusive", "the interval of A reaches beyond tau on a side without clearing it"
    if controls is None:
        return "inconclusive", f"candidate for {label}; control block not run"
    problems = []
    if label == "positive":
        if not controls["a"]["lo_fw"] > -tau:
            problems.append("random ablations alone reach below -tau")
        if not controls["diff"]["hi_fw"] < 0:
            problems.append("target does not differ from the random ablations")
    else:
        if not controls["a"]["hi_fw"] < tau:
            problems.append("random ablations alone reach above tau")
        if not controls["diff"]["lo_fw"] > 0:
            problems.append("target does not differ from the random ablations")
    problems += side_problems
    if problems:
        return "inconclusive", f"candidate for {label}; " + "; ".join(problems)
    return label, f"{label}: interval beyond tau, controls clean, side effects within limits"


def evaluate_ablation(
    cfg: dict, conds: dict[str, dict], groups: list[str], audit_report: dict | None
) -> dict:
    """Apply the ablation rule once to the conditions that exist (no-op included)."""
    from biprism import intervene as iv

    if "noop" not in conds:
        raise GenStudyError("the no-op condition is required")
    a = cfg["analysis"]
    tau = a["tau"]
    min_change = a.get("min_text_change_ablation", 0.10)
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    picks = cs.bootstrap_picks(
        int(inverse.max()) + 1, a["bootstrap_resamples"], a["bootstrap_seed"]
    )
    acc = {n: cs.accuracy_array(c["verdicts"]) for n, c in conds.items()}
    acc_sens = {n: cs.accuracy_array(c["verdicts"], True) for n, c in conds.items()}
    summ = {n: cs._condition_summary(c) for n, c in conds.items()}
    base = summ["noop"]
    soft = a.get("ambiguous_soft", a.get("ambiguous_max", 0.05))

    def share(name: str) -> float:
        counts = summ[name]["counts"]
        total = sum(counts.values())
        return counts["ambiguous"] / total if total else 1.0

    audit_problems = (
        ["audit of steered answers missing"]
        if audit_report is None
        else cs.audit_validity(audit_report, cfg)
    )
    targets: dict[str, dict] = {}
    labels: dict[str, str] = {}
    needs_controls: list[str] = []
    for layer, fam in cs.target_keys(cfg):
        t = cs.target_name(layer, fam)
        name = f"{t}_ablate"
        if name not in conds:
            raise GenStudyError(f"target {t} has no ablation condition")
        problems = list(audit_problems)
        problems += [f"{name}: {p}" for p in cs.v1_condition(summ[name]["counts"], cfg)]
        change = cs.text_change_rate(conds[name]["answers"], conds["noop"]["answers"])
        if change < min_change:
            problems.append(f"answers changed in under {min_change} of rows")
        _, found = iv.side_effects_ok(summ[name], base, cfg["side_effects"])
        side_problems = [f"{name}: {p}" for p in found]
        interval = cs.summarize(acc[name] - acc["noop"], inverse, picks, cfg)
        randoms = sorted(n for n in conds if n.startswith(f"{t}_ablate_random"))
        controls = None
        if randoms:
            pooled = np.mean([acc[n] - acc["noop"] for n in randoms], axis=0)
            controls = {
                "a": cs.summarize(pooled, inverse, picks, cfg),
                "diff": cs.summarize(acc[name] - acc["noop"] - pooled, inverse, picks, cfg),
                "n_random": len(randoms),
            }
        label, reason = decide_ablation(interval, problems, side_problems, controls, tau)
        sens_iv = cs.summarize(acc_sens[name] - acc_sens["noop"], inverse, picks, cfg)
        label, reason = soft_ambiguity(
            label,
            reason,
            max(share(name), share("noop")),
            soft,
            sens_iv,
            tau,
            ABLATION_LABEL_CLASS,
        )
        if controls is None and (interval["hi_fw"] < -tau or interval["lo_fw"] > tau):
            needs_controls.append(t)
        targets[t] = {
            "label": label,
            "reason": reason,
            "A": interval,
            "A_ambiguous_as_incorrect": sens_iv,
            "text_change": change,
            "validity_problems": problems,
            "side_effect_problems": side_problems,
            "controls": controls,
        }
        labels[t] = label
    positives = sorted(t for t, v in labels.items() if v == "positive")
    if positives:
        verdict, why = "necessity suggested", f"positive targets: {positives}"
    elif labels and all(v == "negative" for v in labels.values()):
        verdict, why = "no effect larger than tau found", "all targets negative"
    else:
        verdict, why = "inconclusive", ", ".join(f"{t}={v}" for t, v in sorted(labels.items()))
    return {
        "verdict": verdict,
        "reason": why,
        "targets": targets,
        "needs_controls": needs_controls,
        "conditions": summ,
        "audit": audit_report,
        "n_rows": len(groups),
        "tau": tau,
    }


# ---------------------------------------------------------------- conditions per claim

CLAIMS = ("C", "L", "M", "N")


def claim_config(cfg: dict, model: str, claim: str) -> dict:
    """The PRE-CAUSAL-001-style configuration of one claim of this study.

    C: steering at +/-alpha on the causal layers of the model (G-C, new models);
    L: steering at +/-alpha on the extension layers (G-L, reference model);
    M: steering at +/-alpha_dose on the causal layers (G-M, reference model);
    N: mean ablation on the causal layers (G-N, reference model)."""
    entry = cfg["models"][model]
    alpha, dose = cfg["intervention"]["alpha"], cfg["intervention"]["alpha_dose"]
    if claim == "C":
        return steering_config(cfg, model, entry["causal_layers"], alpha)
    if claim == "L":
        if "extension_layers" not in entry:
            raise GenStudyError(f"{model} has no extension layers")
        return steering_config(cfg, model, entry["extension_layers"], alpha)
    if claim == "M":
        return steering_config(cfg, model, entry["causal_layers"], dose)
    if claim == "N":
        return steering_config(cfg, model, entry["causal_layers"], alpha)
    raise GenStudyError(f"unknown claim {claim!r}; expected one of {CLAIMS}")


def claim_conditions(
    cfg: dict,
    model: str,
    claim: str,
    block: str = "primary",
    target: str | None = None,
    with_noop: bool = True,
) -> list[dict]:
    """Conditions of one claim. ``primary`` is the always-run block; ``controls`` the controls
    of one target (steering: shuffled, orthogonal and the random directions; ablation: three
    random ablations). The no-op is dropped with ``with_noop=False`` (L, M and N reuse the
    no-op of the PRE-CAUSAL-001 run)."""
    ccfg = claim_config(cfg, model, claim)
    if block == "primary":
        if claim == "N":
            conds = primary_ablation_conditions(ccfg)
            return ([cs.noop_condition()] if with_noop else []) + conds
        conds = cs.primary_conditions(ccfg)
        return conds if with_noop else conds[1:]
    if block != "controls":
        raise GenStudyError(f"unknown block {block!r}")
    if not target:
        raise GenStudyError("a target is required for the control block")
    if claim == "N":
        return ablation_conditions(ccfg, target, with_controls=True)[1:]
    return cs.control_conditions(ccfg, target)


def condition_mean(frozen_meta: dict, cond: dict) -> float:
    """Development mean projection used by an ablation condition (0 for the others)."""
    if cond["mode"] != "ablate":
        return 0.0
    try:
        return float(frozen_meta["targets"][cond["target"]]["means"][cond["dir"]])
    except KeyError as error:
        raise GenStudyError(f"no development mean for {cond['target']}/{cond['dir']}") from error


# ---------------------------------------------------------------- predictive pieces (G-D, G-S)


def depth_profile(lower_bounds: dict[int, float], n_tests: int, level: float = 0.05) -> dict:
    """The per-layer lower bounds beside the Bonferroni level they were computed at.

    The profile is descriptive: no decision is taken at a non-primary layer."""
    return {
        "bonferroni_level": level / n_tests,
        "layers": {int(k): float(v) for k, v in sorted(lower_bounds.items())},
    }


def share_before_answer(
    gain_full: np.ndarray,
    gain_question_remaining: np.ndarray,
    inverse: np.ndarray,
    picks: np.ndarray,
) -> dict:
    """S = 1 - mean(remaining gain) / mean(full gain), block-bootstrap interval.

    ``gain_full`` is the per-row Brier of the output-side predictor minus that with the readout
    added; ``gain_question_remaining`` the per-row Brier of the question-state predictor minus
    that of the fused one (the part of the gain the question state does not recover)."""
    full = np.asarray(gain_full, float)
    rest = np.asarray(gain_question_remaining, float)
    if full.shape != rest.shape or full.ndim != 1:
        raise GenStudyError("per-row gains must be 1-D arrays of the same length")
    n_blocks = picks.shape[1]
    sf = np.bincount(inverse, weights=full, minlength=n_blocks)
    sr = np.bincount(inverse, weights=rest, minlength=n_blocks)
    num, den = sr[picks].sum(axis=1), sf[picks].sum(axis=1)
    ok = den > 0
    est = 1.0 - num[ok] / den[ok]
    lo, hi = np.percentile(est, [2.5, 97.5])
    point = 1.0 - rest.mean() / full.mean()
    return {
        "share": float(point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "label": classify_share(float(lo), float(hi)),
        "resamples_used": int(ok.sum()),
    }


def classify_share(lo: float, hi: float) -> str:
    if lo >= 0.5:
        return "mostly before the answer"
    if hi < 0.5:
        return "mostly at answer time"
    return "mixed"


# ---------------------------------------------------------------- judge concordance (G-J)


def judge_concordance(decision_j0: str, decision_j1: str | None) -> str:
    """``robust`` if both judges give the same decision, ``not robust`` if they differ,
    ``not established`` if J1 failed its validation gate (no J1 decision)."""
    if decision_j1 is None:
        return "not established"
    return "robust" if decision_j0 == decision_j1 else "not robust"


# ---------------------------------------------------------------- pre-written conclusions


def predictive_wording(units: dict[str, dict]) -> dict:
    """Section 9, predictive row. ``units`` maps a model to
    ``{"j1": decision under the cross-model judge or None, "j0": decision under the same-model
    judge}``; decisions are the strings of ``final_eval.decide``."""
    if not units:
        raise GenStudyError("no model")
    j1 = {m: u["j1"] for m, u in units.items()}
    j0 = {m: u["j0"] for m, u in units.items()}
    n = len(units)
    supported_j1 = sorted(m for m, v in j1.items() if v == "supported")
    supported_j0 = sorted(m for m, v in j0.items() if v == "supported")
    robust = all(
        j1[m] is not None and j1[m] == j0[m] for m in units
    )  # same decision under both judges, and J1 validated
    if len(supported_j1) == n and robust:
        key = "all_supported_robust"
        text = (
            f"In the {n} models tested, the readout adds predictive information about answer "
            "correctness beyond output-side signals, independent of the judge"
        )
    elif len(supported_j1) >= 2 or (len(supported_j0) == n and not robust):
        key = "partial"
        text = (
            f"The effect appears in {max(len(supported_j1), len(supported_j0))} of {n} models "
            f"(J1: {supported_j1}; J0: {supported_j0}) and under the judges stated; "
            "it is not a general property of these models"
        )
    elif len(supported_j1) <= 1 and any(v == "supported" for v in j1.values()):
        key = "single_model"
        text = f"The effect did not generalise beyond the model(s) listed: {supported_j1}"
    elif any(v not in ("supported", "not_supported_or_inconclusive") for v in j1.values()) or any(
        v is None for v in j1.values()
    ):
        key = "inconclusive"
        text = "Inconclusive for at least one model; no claim about that model"
    else:
        key = "none_supported"
        text = "The effect was not supported in any of the models tested"
    return {"key": key, "text": text, "supported_j1": supported_j1, "supported_j0": supported_j0}


def causal_wording(
    steer: dict[str, str], ablation: str | None = None, reversed_targets: list[str] | None = None
) -> dict:
    """Section 9, causal row. ``steer`` maps a claim (for example ``G-C:G1``, ``G-L:G4``,
    ``G-M:G4``) to its study verdict; ``ablation`` is the G-N verdict."""
    verdicts = list(steer.values()) + ([ablation] if ablation else [])
    positives = sorted(k for k, v in steer.items() if v == "causal effect supported")
    if reversed_targets:
        return {
            "key": "reversed",
            "text": "Reported as opposite to the prediction, not as support: "
            + ", ".join(sorted(reversed_targets)),
        }
    if positives:
        return {
            "key": "positive",
            "text": (
                "A causal handle exists in the configuration(s) "
                + ", ".join(positives)
                + "; nothing is said about other configurations"
            ),
        }
    if ablation == "necessity suggested":
        return {
            "key": "ablation_only",
            "text": "Suggests necessity at that layer in that model; sufficiency not shown",
        }
    if verdicts and all(v == "no effect larger than tau found" for v in verdicts):
        return {
            "key": "all_negative",
            "text": (
                "In the models, layers and push sizes tested, no direction fitted to predict "
                "correctness acted as a handle for correctness"
            ),
        }
    return {"key": "mixed", "text": "Mixed or inconclusive; stated as such"}


def headline(predictive: dict, causal: dict, share: dict[str, str]) -> str:
    """The conjunction of the two rows, as section 9 words it."""
    pred_ok = predictive["key"] in ("all_supported_robust", "partial")
    if pred_ok and causal["key"] == "all_negative":
        base = "Predictive but not causal in the tested set-ups"
    else:
        base = f"Predictive row: {predictive['key']}; causal row: {causal['key']}"
    parts = ", ".join(f"{m}: {s}" for m, s in sorted(share.items()))
    return f"{base}. Share of the gain available before the answer: {parts}"
