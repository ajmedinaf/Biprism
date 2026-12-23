"""Directions, interventions and the pre-set causal rule for the exploratory pilot.

The numpy parts are torch-free. The hook builder imports torch inside the function.
Nothing here reads an evaluation split.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from biprism.core.models import LogisticRidge


class InterveneError(ValueError):
    """Raised for an invalid intervention configuration or direction."""


def load_causal_config(path: str | Path) -> dict:
    """Read the pilot TOML and check the fields the code relies on."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    for table, keys in {
        "pilot": ["layer", "n_rows", "row_sample_seed", "l2", "random_seeds", "max_new_tokens"],
        "intervention": ["alphas", "noop_alpha"],
        "rule": [
            "negative_half_width",
            "max_empty_increase",
            "length_ratio_min",
            "length_ratio_max",
        ],
    }.items():
        if table not in data:
            raise InterveneError(f"missing table [{table}]")
        for key in keys:
            if key not in data[table]:
                raise InterveneError(f"missing {table}.{key}")
    alphas = data["intervention"]["alphas"]
    if len(alphas) != 2 or alphas[0] >= 0 or alphas[1] <= 0:
        raise InterveneError("alphas must be [negative, positive]")
    if len(data["pilot"]["random_seeds"]) < 5:
        raise InterveneError("at least 5 random seeds are required")
    return data


def _unit(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm == 0:
        raise InterveneError("zero direction")
    return v / norm


def readout_direction(X: Any, y: Any, l2: float) -> np.ndarray:
    """Unit direction in raw residual space of the ridge readout fitted on ``X, y``."""
    model = LogisticRidge(l2).fit(X, y)
    return _unit(model.coef_ / model.scale_)


def random_direction(dim: int, seed: int) -> np.ndarray:
    return _unit(np.random.default_rng(seed).standard_normal(dim))


def orthogonal_direction(base: np.ndarray, seed: int) -> np.ndarray:
    """A random unit direction with no component along ``base``."""
    v = np.random.default_rng(seed).standard_normal(base.shape[0])
    v = v - float(v @ base) * base
    return _unit(v)


def projection_stats(X: Any, d: np.ndarray) -> tuple[float, float]:
    """Mean and standard deviation of the projections of the rows of ``X`` on ``d``."""
    p = np.asarray(X, dtype=np.float64) @ d
    return float(p.mean()), float(p.std())


def steer(x: np.ndarray, d: np.ndarray, magnitude: float) -> np.ndarray:
    """Add ``magnitude * d`` to every row of ``x`` (last axis is the hidden size)."""
    return x + magnitude * d


def ablate(x: np.ndarray, d: np.ndarray, mean_projection: float) -> np.ndarray:
    """Replace the projection of every row on ``d`` by its development mean."""
    proj = x @ d
    return x - (proj - mean_projection)[..., None] * d


def grouped_rate_change(
    cond: np.ndarray, base: np.ndarray, groups: np.ndarray, resamples: int, seed: int
) -> dict:
    """Paired change in a 0/1 rate against the baseline, bootstrap over whole groups."""
    cond, base = np.asarray(cond, float), np.asarray(base, float)
    diff = cond - base
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    index = [np.flatnonzero(groups == g) for g in uniq]
    rng = np.random.default_rng(seed)
    est = np.empty(resamples)
    for b in range(resamples):
        pick = rng.integers(0, len(uniq), len(uniq))
        rows = np.concatenate([index[i] for i in pick])
        est[b] = diff[rows].mean()
    lo, hi = np.percentile(est, [2.5, 97.5])
    return {
        "estimate": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_rows": int(len(diff)),
        "n_groups": int(len(uniq)),
        "resamples": int(resamples),
    }


def side_effects_ok(cond: dict, base: dict, rule: dict) -> tuple[bool, list[str]]:
    """Check empty answers and answer length against the no-op, on rows and unrelated prompts."""
    problems = []
    for part in ("rows", "unrelated"):
        if cond[part]["empty_rate"] - base[part]["empty_rate"] > rule["max_empty_increase"]:
            problems.append(
                f"empty answers on {part} rose by more than {rule['max_empty_increase']}"
            )
        b = base[part]["mean_words"]
        ratio = cond[part]["mean_words"] / b if b else 1.0
        if not rule["length_ratio_min"] <= ratio <= rule["length_ratio_max"]:
            problems.append(f"mean answer length on {part} changed by a factor {ratio:.3f}")
    return (not problems), problems


def decide_causal(target: dict, controls: dict, side: dict, rule: dict) -> tuple[str, str]:
    """Apply the pre-set rule.

    ``target`` maps ``"plus"`` and ``"minus"`` to a rate-change dict. ``controls`` maps a
    control name to the same structure (steering controls only). ``side`` maps ``"plus"`` and
    ``"minus"`` to ``(ok, problems)`` for the target.
    """
    plus, minus = target["plus"], target["minus"]
    half = rule["negative_half_width"]
    max_ctrl = {
        k: max(abs(c[k]["estimate"]) for c in controls.values()) if controls else 0.0
        for k in ("plus", "minus")
    }
    direction = plus["ci_low"] > 0 and minus["ci_high"] < 0
    beats = abs(plus["estimate"]) > max_ctrl["plus"] and abs(minus["estimate"]) > max_ctrl["minus"]
    side_ok = side["plus"][0] and side["minus"][0]
    if direction and beats and side_ok:
        return "positive", (
            "steering along the readout raises correctness at +alpha and lowers it at -alpha, "
            "beyond every control direction, without side-effect violations"
        )
    null_plus = plus["ci_low"] <= 0 <= plus["ci_high"]
    null_minus = minus["ci_low"] <= 0 <= minus["ci_high"]
    narrow = (plus["ci_high"] - plus["ci_low"]) / 2 <= half and (
        (minus["ci_high"] - minus["ci_low"]) / 2 <= half
    )
    if null_plus and null_minus and narrow:
        return "negative", (f"both intervals include 0 and have a half-width of at most {half}")
    reasons = []
    if not direction:
        reasons.append("the target intervals do not show the predicted dose response")
    if direction and not beats:
        reasons.append("a control direction moved correctness as much as the target")
    if not side_ok:
        reasons.append(
            "side-effect limits were violated: " + "; ".join(side["plus"][1] + side["minus"][1])
        )
    if null_plus and null_minus and not narrow:
        reasons.append("intervals include 0 but are wider than the negative half-width")
    return "inconclusive", "; ".join(reasons) or "no clause of the rule is met"


def make_hook(mode: str, d: np.ndarray | None, magnitude: float, mean_projection: float):
    """Forward hook for the layer output: ``noop``, ``steer`` or ``ablate``.

    ``noop`` returns the output untouched (the hook machinery is still installed).
    """
    import torch

    if mode == "noop":
        return lambda _m, _i, output: output
    if d is None:
        raise InterveneError("a direction is required")

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        unit = torch.as_tensor(d, dtype=torch.float32, device=hidden.device)
        h = hidden.float()
        if mode == "steer":
            new = h + magnitude * unit
        elif mode == "ablate":
            proj = h @ unit
            new = h - (proj - mean_projection).unsqueeze(-1) * unit
        else:
            raise InterveneError(f"unknown mode {mode!r}")
        new = new.to(hidden.dtype)
        return (new, *output[1:]) if is_tuple else new

    return hook


def apply_rows(
    hidden: Any,
    attention_mask: Any,
    mode: str,
    d: np.ndarray | None,
    magnitude: float,
    mean_projection: float,
) -> np.ndarray:
    """Apply ``noop``, ``steer`` or ``ablate`` to real tokens of a padded batch only.

    ``hidden`` is ``[batch, seq, hidden]`` and ``attention_mask`` is ``[batch, seq]``.
    Padding positions are returned unchanged. Each row is transformed independently, so
    a batch gives the same result as running its rows one at a time.
    """
    h = np.array(hidden, dtype=np.float32, copy=True)
    keep = np.asarray(attention_mask, dtype=bool)
    if h.ndim != 3 or keep.shape != h.shape[:2]:
        raise InterveneError(f"shape mismatch: hidden {h.shape}, mask {keep.shape}")
    if mode == "noop":
        return h
    if d is None:
        raise InterveneError("a direction is required")
    unit = np.asarray(d, dtype=np.float32)
    real = h[keep]  # [n_real, hidden]
    if mode == "steer":
        out = steer(real, unit, magnitude)
    elif mode == "ablate":
        out = ablate(real, unit, mean_projection)
    else:
        raise InterveneError(f"unknown mode {mode!r}")
    h[keep] = out.astype(np.float32)
    return h
