"""PRE-CAUSAL-001: targets, conditions, statistics and the decision rule. numpy only, no model.

Everything that decides a verdict lives here so that it can be tested without a GPU. The note
``docs/preregistration/PRE-CAUSAL-001.md`` is the authority; ``configs/causal_study_1.toml``
mirrors its parameters. Nothing here reads a study-sample answer on its own.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from biprism import intervene as iv
from biprism.analysis import oof_model, pick_l2
from biprism.metrics import auroc

FAMILY_CODE = {"answer_state": 0, "question_state": 1}
FAMILY_LETTER = {"answer_state": "a", "question_state": "q"}
VECTOR_KEY = {"answer_state": "last", "question_state": "prompt_last"}
CONTROL_KINDS = ("shuffled", "orthogonal")


class CausalStudyError(ValueError):
    """Raised for an invalid study configuration or input."""


def load_study_config(path: str | Path) -> dict:
    """Read the study TOML and check the fields the code relies on."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    required = {
        "study": ["layers", "families", "n_study", "draw_seed", "max_new_tokens"],
        "directions": ["l2_grid", "cv_folds", "cv_seed", "random_base_seeds"],
        "intervention": ["alpha", "noop_alpha"],
        "analysis": [
            "tau",
            "n_targets",
            "alpha_familywise",
            "bootstrap_resamples",
            "bootstrap_seed",
            "negative_level",
            "n_min_per_class",
            "ambiguous_max",
            "min_text_change",
        ],
        "side_effects": ["max_empty_increase", "length_ratio_min", "length_ratio_max"],
        "audit": ["n_rows", "seed", "min_agreement", "min_kappa"],
    }
    for table, keys in required.items():
        if table not in data:
            raise CausalStudyError(f"missing table [{table}]")
        for key in keys:
            if key not in data[table]:
                raise CausalStudyError(f"missing {table}.{key}")
    cfg = data
    if cfg["intervention"]["alpha"] <= 0:
        raise CausalStudyError("alpha must be positive")
    if any(f not in FAMILY_CODE for f in cfg["study"]["families"]):
        raise CausalStudyError("unknown direction family")
    if len(cfg["directions"]["random_base_seeds"]) < 5:
        raise CausalStudyError("at least 5 random directions are required")
    expected = len(cfg["study"]["layers"]) * len(cfg["study"]["families"])
    if cfg["analysis"]["n_targets"] != expected:
        raise CausalStudyError("n_targets must equal layers x families")
    if not 0 < cfg["analysis"]["tau"] < 1:
        raise CausalStudyError("tau must be in (0, 1)")
    return cfg


# ---------------------------------------------------------------- targets and directions


def target_name(layer: int, family: str) -> str:
    return f"{FAMILY_LETTER[family]}{layer}"


def target_keys(cfg: dict) -> list[tuple[int, str]]:
    return [(layer, fam) for layer in cfg["study"]["layers"] for fam in cfg["study"]["families"]]


def control_rng(base: int, layer: int, family: str) -> np.random.Generator:
    """The generator of one control direction: ``default_rng([base, layer, family_code])``."""
    return np.random.default_rng([int(base), int(layer), FAMILY_CODE[family]])


def _unit(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm == 0:
        raise CausalStudyError("zero direction")
    return v / norm


def random_unit(dim: int, rng: np.random.Generator) -> np.ndarray:
    return _unit(rng.standard_normal(dim))


def orthogonal_unit(base: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(base.shape[0])
    return _unit(v - float(v @ base) * base)


def build_target(X: Any, y: Any, groups: Any, layer: int, family: str, cfg: dict) -> dict:
    """Target direction, its controls, sigma and development statistics for one target.

    Fitted on development rows only. The penalty comes from the grouped out-of-fold Brier."""
    d = cfg["directions"]
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    groups = np.asarray(groups)
    l2, scores = pick_l2(X, y, groups, d["cv_folds"], d["cv_seed"], grid=tuple(d["l2_grid"]))
    target = iv.readout_direction(X, y, l2)
    shuffled_rng = control_rng(d["shuffled_base_seed"], layer, family)
    shuffled = iv.readout_direction(X, shuffled_rng.permutation(y), l2)
    orthogonal = orthogonal_unit(target, control_rng(d["orthogonal_base_seed"], layer, family))
    dirs = {"target": target, "shuffled": shuffled, "orthogonal": orthogonal}
    for i, base in enumerate(d["random_base_seeds"], start=1):
        dirs[f"random{i}"] = random_unit(X.shape[1], control_rng(base, layer, family))
    oof = oof_model(X, y, groups, l2, d["cv_folds"], d["cv_seed"])
    return {
        "name": target_name(layer, family),
        "layer": layer,
        "family": family,
        "l2": float(l2),
        "l2_oof_brier": {str(k): float(v) for k, v in scores.items()},
        "dirs": dirs,
        "sigma": iv.projection_stats(X, target)[1],
        "means": {k: iv.projection_stats(X, v)[0] for k, v in dirs.items()},
        "dev_oof_auroc": float(auroc(y, oof)),
        "n_dev": int(len(y)),
    }


# ---------------------------------------------------------------- conditions


def noop_condition() -> dict:
    return {"name": "noop", "target": None, "dir": None, "alpha": 0.0, "mode": "noop"}


def _steer_pair(target: str, direction: str, alpha: float) -> list[dict]:
    return [
        {
            "name": f"{target}_{direction}_{sign}",
            "target": target,
            "dir": direction,
            "alpha": a,
            "mode": "steer",
        }
        for sign, a in (("m", -alpha), ("p", alpha))
    ]


def primary_conditions(cfg: dict) -> list[dict]:
    """No-op plus every target at both signs: 13 conditions for the confirmed design."""
    alpha = cfg["intervention"]["alpha"]
    out = [noop_condition()]
    for layer, fam in target_keys(cfg):
        out += _steer_pair(target_name(layer, fam), "target", alpha)
    return out


def control_conditions(cfg: dict, target: str) -> list[dict]:
    """Shuffled, orthogonal and the random directions of one target (14 conditions)."""
    alpha = cfg["intervention"]["alpha"]
    names = list(CONTROL_KINDS) + [
        f"random{i}" for i in range(1, len(cfg["directions"]["random_base_seeds"]) + 1)
    ]
    out: list[dict] = []
    for name in names:
        out += _steer_pair(target, name, alpha)
    return out


# ---------------------------------------------------------------- statistics


def accuracy_array(verdicts: list[str], ambiguous_as_incorrect: bool = False) -> np.ndarray:
    """1.0 correct, 0.0 incorrect, NaN ambiguous (or 0.0 with the sensitivity switch)."""
    fill = 0.0 if ambiguous_as_incorrect else np.nan
    return np.array(
        [1.0 if v == "correct" else 0.0 if v == "incorrect" else fill for v in verdicts], float
    )


def bootstrap_picks(n_blocks: int, resamples: int, seed: int) -> np.ndarray:
    """Block indices of every resample; shared by all contrasts of one analysis."""
    return np.random.default_rng(seed).integers(0, n_blocks, size=(resamples, n_blocks))


def summarize(values: np.ndarray, inverse: np.ndarray, picks: np.ndarray, cfg: dict) -> dict:
    """Mean of per-row values (NaN rows dropped), 95% and family-wise block-bootstrap intervals."""
    values = np.asarray(values, float)
    n_blocks = picks.shape[1]
    ok = ~np.isnan(values)
    if not ok.any():
        raise CausalStudyError("no complete row for a contrast")
    sums = np.bincount(inverse[ok], weights=values[ok], minlength=n_blocks)
    counts = np.bincount(inverse[ok], minlength=n_blocks).astype(float)
    denom = counts[picks].sum(axis=1)
    valid = denom > 0
    est = sums[picks].sum(axis=1)[valid] / denom[valid]
    a = cfg["analysis"]
    fw = a["alpha_familywise"] / a["n_targets"]
    lo95, hi95 = np.percentile(
        est, [100 * (1 - a["negative_level"]) / 2, 100 * (1 + a["negative_level"]) / 2]
    )
    lo_fw, hi_fw = np.percentile(est, [100 * fw / 2, 100 * (1 - fw / 2)])
    return {
        "estimate": float(values[ok].mean()),
        "lo95": float(lo95),
        "hi95": float(hi95),
        "lo_fw": float(lo_fw),
        "hi_fw": float(hi_fw),
        "n_rows": int(ok.sum()),
        "n_blocks": int(n_blocks),
        "resamples_used": int(valid.sum()),
    }


def row_d(acc: dict[str, np.ndarray], target: str, direction: str) -> np.ndarray:
    """Per-row D for one direction of one target: accuracy at +alpha minus at -alpha."""
    return acc[f"{target}_{direction}_p"] - acc[f"{target}_{direction}_m"]


def random_names(acc: dict[str, np.ndarray], target: str) -> list[str]:
    names = sorted({k.split("_")[1] for k in acc if k.startswith(f"{target}_random")})
    return names


def control_rows(acc: dict[str, np.ndarray], target: str, control: str) -> np.ndarray | None:
    """Per-row D of a control; for ``random`` the mean over the random directions."""
    if control == "random":
        names = random_names(acc, target)
        if not names:
            return None
        return np.mean([row_d(acc, target, n) for n in names], axis=0)
    if f"{target}_{control}_p" not in acc:
        return None
    return row_d(acc, target, control)


# ---------------------------------------------------------------- validity and side effects


def v1_condition(counts: dict[str, int], cfg: dict) -> list[str]:
    """``N_min`` per class and ``A_max`` for one condition; returns the problems."""
    a = cfg["analysis"]
    total = sum(counts.get(k, 0) for k in ("correct", "incorrect", "ambiguous"))
    problems = []
    for cls in ("correct", "incorrect"):
        if counts.get(cls, 0) < a["n_min_per_class"]:
            problems.append(f"fewer than {a['n_min_per_class']} {cls} rows")
    if total == 0 or counts.get("ambiguous", 0) / total > a["ambiguous_max"]:
        problems.append(f"ambiguous share above {a['ambiguous_max']}")
    return problems


def text_change_rate(answers: list[str], noop_answers: list[str]) -> float:
    if len(answers) != len(noop_answers) or not answers:
        raise CausalStudyError("answer lists must match and be non-empty")
    return float(np.mean([a != b for a, b in zip(answers, noop_answers, strict=True)]))


def v3_not_inert(rate_plus: float, rate_minus: float, cfg: dict) -> list[str]:
    need = cfg["analysis"]["min_text_change"]
    return (
        [] if min(rate_plus, rate_minus) >= need else [f"answers changed in under {need} of rows"]
    )


def audit_validity(report: dict, cfg: dict) -> list[str]:
    """V4 from ``biprism.judge.agreement`` output on the author's labels of steered answers."""
    a = cfg["audit"]
    agree, kappa = report.get("agreement"), report.get("cohen_kappa")
    problems = []
    if agree is None or agree < a["min_agreement"]:
        problems.append(f"agreement below {a['min_agreement']}")
    if kappa is None or kappa < a["min_kappa"]:
        problems.append(f"kappa below {a['min_kappa']}")
    return problems


def select_audit(pairs: list[tuple[str, str]], n: int, seed: int) -> list[tuple[str, str]]:
    """Uniform draw of (row, condition) pairs without replacement, fixed seed, sorted output."""
    if n > len(pairs):
        raise CausalStudyError("not enough pairs to audit")
    pick = np.random.default_rng(seed).choice(len(pairs), size=n, replace=False)
    return sorted(pairs[i] for i in pick)


def mean_kl(logp_ref: np.ndarray, logp_new: np.ndarray) -> float:
    """Mean over positions of KL(ref || new); inputs are log-probabilities [positions, vocab]."""
    ref, new = np.asarray(logp_ref, np.float64), np.asarray(logp_new, np.float64)
    if ref.shape != new.shape:
        raise CausalStudyError("log-probability shapes differ")
    return float((np.exp(ref) * (ref - new)).sum(axis=1).mean())


# ---------------------------------------------------------------- decision rule


def primary_class(d: dict, tau: float) -> str:
    """Section 8 steps 2 and 3 of the note, from the intervals of D alone."""
    if d["lo95"] > -tau and d["hi95"] < tau:
        return "negative"
    if d["lo_fw"] > tau:
        return "candidate_positive"
    if d["hi_fw"] < -tau:
        return "candidate_reversed"
    return "inconclusive"


def decide_target(
    d: dict,
    validity_problems: list[str],
    side_problems: list[str],
    controls: dict[str, dict] | None,
    tau: float,
) -> tuple[str, str]:
    """Label of one target.

    ``controls`` maps ``shuffled``, ``orthogonal`` and ``random`` to
    ``{"d": interval of the control's D, "diff": interval of D(target) - D(control)}``;
    ``None`` when the control block was not run."""
    if validity_problems:
        return "inconclusive", "validity: " + "; ".join(validity_problems)
    cls = primary_class(d, tau)
    if cls == "negative":
        return "negative", f"the 95% interval of D lies inside (-{tau}, {tau})"
    if cls == "inconclusive":
        return "inconclusive", "the interval of D reaches beyond tau on a side without clearing it"
    sign = 1 if cls == "candidate_positive" else -1
    label = "positive" if sign == 1 else "reversed"
    if controls is None:
        return "inconclusive", f"candidate for {label}; control block not run"
    needed = ("shuffled", "orthogonal", "random")
    missing = [c for c in needed if c not in controls]
    if missing:
        return "inconclusive", f"candidate for {label}; controls missing: {missing}"
    problems = []
    for name in needed:
        diff, dc = controls[name]["diff"], controls[name]["d"]
        if sign == 1:
            if not diff["lo_fw"] > 0:
                problems.append(f"{name}: target does not beat the control")
            if dc["lo_fw"] > 0:
                problems.append(f"{name}: control itself has a lower bound above 0")
        else:
            if not diff["hi_fw"] < 0:
                problems.append(f"{name}: target does not differ from the control")
            if dc["hi_fw"] < 0:
                problems.append(f"{name}: control itself has an upper bound below 0")
    problems += side_problems
    if problems:
        return "inconclusive", f"candidate for {label}; " + "; ".join(problems)
    return label, f"{label}: interval beyond tau, controls clean, side effects within limits"


def decide_study(labels: dict[str, str]) -> tuple[str, str]:
    positives = sorted(t for t, v in labels.items() if v == "positive")
    reversed_ = sorted(t for t, v in labels.items() if v == "reversed")
    if positives:
        extra = f"; reversed: {reversed_}" if reversed_ else ""
        return "causal effect supported", f"positive targets: {positives}{extra}"
    if labels and all(v == "negative" for v in labels.values()):
        return "no effect larger than tau found", "all targets negative"
    return "inconclusive", "labels: " + ", ".join(f"{t}={v}" for t, v in sorted(labels.items()))


# ---------------------------------------------------------------- the analysis, in one function


def _stats(answers: list[str]) -> dict:
    words = [len(a.split()) for a in answers]
    return {
        "n": len(answers),
        "empty_rate": float(np.mean([w == 0 for w in words])),
        "mean_words": float(np.mean(words)),
    }


def _condition_summary(c: dict) -> dict:
    counts = {k: sum(v == k for v in c["verdicts"]) for k in ("correct", "incorrect", "ambiguous")}
    return {"counts": counts, "rows": _stats(c["answers"]), "unrelated": _stats(c["unrelated"])}


def evaluate_study(
    cfg: dict,
    conds: dict[str, dict],
    groups: list[str],
    audit_report: dict | None,
    alias: dict[str, list[str]] | None = None,
) -> dict:
    """Apply the preregistered rule once to the conditions that exist.

    ``conds`` maps a condition name to ``{"verdicts", "answers", "unrelated"}`` (same row order
    in every condition). ``audit_report`` is the agreement of the author's labels of steered
    answers with the judge (V4); ``None`` makes every target inconclusive. Targets that are
    candidates but have no control block are listed in ``needs_controls``."""
    if "noop" not in conds:
        raise CausalStudyError("the no-op condition is required")
    a = cfg["analysis"]
    tau = a["tau"]
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    picks = bootstrap_picks(int(inverse.max()) + 1, a["bootstrap_resamples"], a["bootstrap_seed"])
    acc = {n: accuracy_array(c["verdicts"]) for n, c in conds.items()}
    acc_sens = {n: accuracy_array(c["verdicts"], True) for n, c in conds.items()}
    summ = {n: _condition_summary(c) for n, c in conds.items()}
    base = summ["noop"]
    rule = cfg["side_effects"]
    audit_problems = (
        ["audit of steered answers missing"]
        if audit_report is None
        else audit_validity(audit_report, cfg)
    )
    targets: dict[str, dict] = {}
    labels: dict[str, str] = {}
    needs_controls: list[str] = []
    for layer, fam in target_keys(cfg):
        t = target_name(layer, fam)
        plus, minus = f"{t}_target_p", f"{t}_target_m"
        if plus not in conds or minus not in conds:
            raise CausalStudyError(f"target {t} is missing a primary condition")
        problems = list(audit_problems)
        for name in (plus, minus):
            problems += [f"{name}: {p}" for p in v1_condition(summ[name]["counts"], cfg)]
        change = {
            s: text_change_rate(conds[n]["answers"], conds["noop"]["answers"])
            for s, n in (("p", plus), ("m", minus))
        }
        problems += v3_not_inert(change["p"], change["m"], cfg)
        side_problems: list[str] = []
        for name in (plus, minus):
            _, found = iv.side_effects_ok(summ[name], base, rule)
            side_problems += [f"{name}: {p}" for p in found]
        d = summarize(row_d(acc, t, "target"), inverse, picks, cfg)
        controls = None
        if f"{t}_shuffled_p" in conds:
            controls = {}
            for kind in ("shuffled", "orthogonal", "random"):
                rows = control_rows(acc, t, kind)
                if rows is not None:
                    controls[kind] = {
                        "d": summarize(rows, inverse, picks, cfg),
                        "diff": summarize(row_d(acc, t, "target") - rows, inverse, picks, cfg),
                    }
        label, reason = decide_target(d, problems, side_problems, controls, tau)
        if (
            primary_class(d, tau) in ("candidate_positive", "candidate_reversed")
            and controls is None
        ):
            needs_controls.append(t)
        sens = summarize(row_d(acc_sens, t, "target"), inverse, picks, cfg)
        entry = {
            "label": label,
            "reason": reason,
            "primary_class": primary_class(d, tau),
            "D": d,
            "D_ambiguous_as_incorrect": sens,
            "text_change": change,
            "delta_vs_noop": {
                s: summarize(acc[n] - acc["noop"], inverse, picks, cfg)
                for s, n in (("p", plus), ("m", minus))
            },
            "validity_problems": problems,
            "side_effect_problems": side_problems,
            "controls": controls,
        }
        if alias is not None:
            al = {n: accuracy_array(alias[n]) for n in (plus, minus)}
            entry["D_alias_rule"] = summarize(al[plus] - al[minus], inverse, picks, cfg)
        targets[t] = entry
        labels[t] = label
    verdict, why = decide_study(labels)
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
