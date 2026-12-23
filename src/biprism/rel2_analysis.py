"""PRE-REL-002: the single analysis. Numpy only.

    python -m biprism.rel2_analysis --lab-root . --out docs/validation

Writes ``pre-rel-002-analysis.json`` and ``pre-rel-002-predictions.jsonl`` once. The outcome is an
incorrect answer. Everything is fitted on development groups, thresholds come from calibration
groups, and test groups are scored once.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from biprism.core.analysis import pick_l2
from biprism.core.metrics import auroc, brier, ece
from biprism.core.models import LogisticRidge, oof_predict
from biprism.core.selective import risk_coverage, threshold_at_accuracy, wilson_lower
from biprism.rel1_run import FEATURES, N_ITEMS, SAMPLES, SHARD_SIZE, load_records
from biprism.rel2_run import RUN_DIR, require_freeze

SPLIT_SEED = 31417002
BOOT_SEED = 31417004
FOLD_SEED = 31417005
CONTROL_SEED = 31417006
RESAMPLES = 2000
SHUFFLES = 20  # one shuffle can line up with a real signal by chance
SHARES = (0.45, 0.15)  # development and calibration; the rest is test
BASE_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)
STATE_GRID = (100.0, 1000.0, 10_000.0, 100_000.0)
USEFUL = 0.01
CONTROL_MAX = 0.001
CLASS_MIN = 200
TRUNCATED_MAX = 0.10
TARGETS = (0.5, 0.7, 0.9)
MIN_ACCEPTED = 30
METRICS = ("brier", "auroc", "ece")
PREDICTORS = (
    "base_rate",
    "ptrue",
    "sampling",
    "output",
    "B",
    "B+S",
    "B+A",
    "S",
    "B+shuffled",
    "B+random",
    "B+facts",
    "B+facts+S",
)
CONTRASTS = {
    "primary": ("B", "B+S"),
    "answer_state": ("B", "B+A"),
    "answer_beyond_question": ("B+S", "B+A"),
    "ptrue_alone": ("ptrue", "B+S"),
    "control_shuffled": ("B", "B+shuffled"),
    "control_random": ("B", "B+random"),
    "sensitivity_facts": ("B+facts", "B+facts+S"),
}


def split_parts(groups) -> np.ndarray:
    """``dev``, ``cal`` or ``test`` per row. Whole groups, seeded."""
    groups = np.asarray(groups)
    labels = np.unique(groups)
    order = np.random.default_rng(SPLIT_SEED).permutation(labels)
    a = round(SHARES[0] * len(labels))
    b = a + round(SHARES[1] * len(labels))
    part = {g: "dev" if i < a else "cal" if i < b else "test" for i, g in enumerate(order)}
    return np.array([part[g] for g in groups])


def build(records: list[dict], states: np.ndarray) -> dict:
    output = np.array([[r["features"][f] for f in FEATURES] for r in records])
    sampling = np.array([[r["self_consistency"], r["semantic_entropy"]] for r in records])
    ptrue = np.array([[r["ptrue_logit"]] for r in records])
    sources = sorted({r["source"] for r in records})
    question = np.array([[r["question_tokens"]] for r in records], dtype=float)
    return {
        "row_ids": [r["row_id"] for r in records],
        "groups": np.array([r["group"] for r in records]),
        "y": np.array([not r["correct"] for r in records], dtype=float),
        "output": output,
        "sampling": sampling,
        "ptrue": ptrue,
        "B": np.hstack([output, sampling, ptrue, question]),
        "facts": np.array(
            [[np.log(r["n_gold"]), *(r["source"] == s for s in sources[1:])] for r in records],
            dtype=float,
        ),
        "S": states[:, 0].astype(np.float64),
        "A": states[:, 1].astype(np.float64),
    }


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))[:, None]


def predict(data: dict, part: np.ndarray) -> tuple[dict, dict]:
    """Probability of an incorrect answer for every row and predictor, and the penalties used."""
    dev = part == "dev"
    y, groups = data["y"][dev], data["groups"][dev]
    penalties: dict[str, float] = {}

    def plain(name: str, x: np.ndarray) -> np.ndarray:
        l2 = penalties[name] = pick_l2(x[dev], y, groups, 5, FOLD_SEED, BASE_GRID)[0]
        return LogisticRidge(l2).fit(x[dev], y).predict_proba(x)

    def readout(name: str, x: np.ndarray, target: np.ndarray = y, l2: float | None = None):
        """Logit of the readout: out of fold on development rows, one fit elsewhere."""
        l2 = l2 or pick_l2(x[dev], target, groups, 5, FOLD_SEED, STATE_GRID)[0]
        penalties[name] = l2
        z = _logit(LogisticRidge(l2).fit(x[dev], target).predict_proba(x))
        inner = z.copy()
        inner[dev] = _logit(oof_predict(x[dev], target, groups, l2, 5, FOLD_SEED))
        return inner

    def fused(base: np.ndarray, z: np.ndarray, l2: float) -> np.ndarray:
        x = np.hstack([base, z])
        return LogisticRidge(l2).fit(x[dev], y).predict_proba(x)

    out = {"base_rate": np.full(len(part), y.mean())}
    for name in ("ptrue", "sampling", "output", "B"):
        out[name] = plain(name, data[name])
    wide = np.hstack([data["B"], data["facts"]])
    out["B+facts"] = plain("B+facts", wide)
    z_s, z_a = readout("S", data["S"]), readout("A", data["A"])
    out["S"] = 1 / (1 + np.exp(-z_s[:, 0]))
    out["B+S"] = fused(data["B"], z_s, penalties["B"])
    out["B+A"] = fused(data["B"], z_a, penalties["B"])
    out["B+facts+S"] = fused(wide, z_s, penalties["B+facts"])
    rng = np.random.default_rng(CONTROL_SEED)
    shuffled = []
    for _ in range(SHUFFLES):
        z = readout("shuffled", data["S"], rng.permutation(y), penalties["S"])
        shuffled.append(fused(data["B"], z, penalties["B"]))
    out["B+shuffled"] = np.stack(shuffled)
    z = readout("random", rng.normal(size=data["S"].shape), y, penalties["S"])
    out["B+random"] = fused(data["B"], z, penalties["B"])
    return out, penalties


def _metrics(y, p) -> list[float]:
    """Brier, AUROC and ECE. For several shuffles, the mean of each metric over the shuffles."""
    if p.ndim == 2:
        return list(np.mean([_metrics(y, row) for row in p], axis=0))
    ranked = np.nan if np.ptp(p) == 0 or np.ptp(y) == 0 else auroc(y, p)
    return [brier(y, p), ranked, ece(y, p)]


def _ci(values: np.ndarray) -> list[float]:
    return [float(v) for v in np.nanpercentile(values, (2.5, 97.5))]


def _number(value: float) -> float | None:
    return None if np.isnan(value) else float(value)


def operating_points(y, p, part) -> dict:
    """Threshold from calibration rows, applied to test rows, per target accuracy."""
    cal, test = part == "cal", part == "test"
    right, trust = 1.0 - y, 1.0 - p
    out = {}
    for target in TARGETS:
        cut = threshold_at_accuracy(right[cal], trust[cal], target, MIN_ACCEPTED)
        taken = trust[test] >= cut if cut is not None else np.zeros(test.sum(), dtype=bool)
        n, hits = int(taken.sum()), int(right[test][taken].sum())
        out[f"{target:.2f}"] = {
            "threshold": cut,
            "accepted": n,
            "coverage": float(taken.mean()),
            "accuracy": hits / n if n else None,
            "accuracy_wilson95": [wilson_lower(hits, n), 1 - wilson_lower(n - hits, n)]
            if n
            else None,
            "target_kept": bool(hits / n >= target) if n else None,
        }
    return out


def evaluate(data: dict, resamples: int = RESAMPLES) -> tuple[dict, dict, np.ndarray]:
    part = split_parts(data["groups"])
    predictions, penalties = predict(data, part)
    test = part == "test"
    y, groups = data["y"][test], data["groups"][test]
    p = {name: predictions[name][..., test] for name in PREDICTORS}
    # Thresholds, curves and stored predictions of the shuffled control are those of its first shuffle.
    single = {name: np.atleast_2d(predictions[name])[0] for name in PREDICTORS}
    points = {n: operating_points(data["y"], single[n], part) for n in PREDICTORS}
    taken = {
        (name, t): 1.0 - p[name] >= (np.inf if v["threshold"] is None else v["threshold"])
        for name in ("B", "B+S")
        for t, v in points[name].items()
    }
    raw = {name: np.array(_metrics(y, p[name])) for name in PREDICTORS}
    labels, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(labels))]
    rng = np.random.default_rng(BOOT_SEED)
    boot = {name: np.empty((resamples, 3)) for name in PREDICTORS}
    cover = {t: np.empty(resamples) for t in points["B"]}
    for b in range(resamples):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(labels), len(labels))])
        for name in PREDICTORS:
            boot[name][b] = _metrics(y[idx], p[name][..., idx])
        for t in cover:
            cover[t][b] = taken["B+S", t][idx].mean() - taken["B", t][idx].mean()
    scores = {}
    for name in PREDICTORS:
        curve = risk_coverage(1.0 - y, 1.0 - single[name][test])
        accepted = np.array([c["accepted"] for c in curve])
        risk = np.array([1.0 - c["accuracy"] for c in curve])
        scores[name] = {
            **{m: _number(raw[name][i]) for i, m in enumerate(METRICS)},
            **{
                f"{m}_ci95": None if np.isnan(raw[name][i]) else _ci(boot[name][:, i])
                for i, m in enumerate(METRICS)
            },
            "fixed_threshold": points[name],
            "risk_coverage_area": float((risk * np.diff(accepted, prepend=0)).sum() / len(y)),
            "risk_coverage_curve": [
                {"coverage": float(curve[i]["coverage"]), "risk": float(risk[i])}
                for i in np.unique(np.linspace(0, len(curve) - 1, 101).astype(int))
            ],
        }
    contrasts = {}
    for title, (base, new) in CONTRASTS.items():
        sign = np.array([1.0, -1.0, 1.0])  # positive favours the second predictor
        diff, spread = sign * (raw[base] - raw[new]), sign * (boot[base] - boot[new])
        contrasts[title] = {
            "base": base,
            "new": new,
            **{
                f"{m}_gain": {"estimate": float(diff[i]), "ci95": _ci(spread[:, i])}
                for i, m in enumerate(METRICS)
            },
        }
    contrasts["primary"]["coverage_gain_fixed_threshold"] = {
        t: {
            "estimate": points["B+S"][t]["coverage"] - points["B"][t]["coverage"],
            "ci95": _ci(cover[t]),
        }
        for t in cover
    }
    question = boot["B"][:, 0] - boot["B+S"][:, 0]
    answer = boot["B"][:, 0] - boot["B+A"][:, 0]
    whole = raw["B"][0] - raw["B+A"][0]
    share = {
        "estimate": float((raw["B"][0] - raw["B+S"][0]) / whole) if whole > 0 else None,
        "ci95": _ci(question / answer) if (answer > 0).all() else None,
    }
    result = {
        "penalties": penalties,
        "groups": {
            k: int(len(np.unique(data["groups"][part == k]))) for k in ("dev", "cal", "test")
        },
        "scores": scores,
        "contrasts": contrasts,
        "share_before_answer": share,
    }
    return result, single, part


def decide(contrasts: dict) -> dict:
    gain = contrasts["primary"]["brier_gain"]
    low, high = gain["ci95"]
    failed = [
        name
        for name in ("control_shuffled", "control_random")
        if contrasts[name]["brier_gain"]["ci95"][0] > 0
        and contrasts[name]["brier_gain"]["estimate"] > CONTROL_MAX
    ]
    if failed:
        verdict = "cannot be established"
    elif low > 0 and gain["estimate"] >= USEFUL:
        verdict = "supported"
    elif high < USEFUL:
        verdict = "not supported"
    else:
        verdict = "inconclusive"
    return {
        "decision": verdict,
        "failed_controls": failed,
        "meets_line1_rule": bool(low > USEFUL and not failed),
    }


def gates(records: list[dict], states: np.ndarray, part: np.ndarray) -> dict[str, bool]:
    y = np.array([not r["correct"] for r in records])
    small = min(int((y[part == k] == v).sum()) for k in ("dev", "test") for v in (True, False))
    return {
        "R1_complete": len({r["row_id"] for r in records}) == N_ITEMS
        and all(len(r["samples"]) == SAMPLES for r in records),
        "R2_truncation": float(np.mean([r["truncated"] for r in records])) <= TRUNCATED_MAX,
        "R3_classes": small >= CLASS_MIN,
        "R4_numbers": bool(np.isfinite(states).all())
        and bool(np.isfinite([r["ptrue_logit"] for r in records]).all()),
    }


def missing_fields(result: dict) -> list[str]:
    """Metrics that the protocol requires and the result does not have."""
    out = []
    for name in PREDICTORS:
        score = result["scores"].get(name, {})
        fields = [*METRICS, *(f"{m}_ci95" for m in METRICS), "risk_coverage_area"]
        absent = [f for f in fields if f not in score]
        if name != "base_rate":  # a constant has no ranking
            absent += [f for f in fields if f in score and score[f] is None]
        points = score.get("fixed_threshold", {})
        absent += [f"threshold {t}" for t in TARGETS if f"{t:.2f}" not in points]
        out += [f"{name}: {f}" for f in absent]
    for title in CONTRASTS:
        contrast = result["contrasts"].get(title, {})
        out += [f"{title}: {m}" for m in METRICS if f"{m}_gain" not in contrast]
    return out


def analyse(records: list[dict], states: np.ndarray, resamples: int = RESAMPLES):
    part = split_parts([r["group"] for r in records])
    passed = gates(records, states, part)
    counts = {
        k: {
            "rows": int((part == k).sum()),
            "incorrect": int(
                sum(not r["correct"] for r, q in zip(records, part, strict=True) if q == k)
            ),
        }
        for k in ("dev", "cal", "test")
    }
    head = {
        "study": "PRE-REL-002",
        "gates": passed,
        "counts": counts,
        "abstained": sum(r["abstained"] for r in records),
        "empty": sum(r["empty"] for r in records),
        "truncated": sum(r["truncated"] for r in records),
    }
    if not all(passed.values()):
        return {**head, "decision": "cannot be established"}, []
    data = build(records, states)
    result, predictions, part = evaluate(data, resamples)
    gaps = missing_fields(result)
    if gaps:
        raise SystemExit(f"required metrics are missing: {gaps}")
    rows = [
        {
            "row_id": rid,
            "group": str(data["groups"][i]),
            "part": str(part[i]),
            "incorrect": int(data["y"][i]),
            "p_incorrect": {n: round(float(predictions[n][i]), 6) for n in PREDICTORS},
        }
        for i, rid in enumerate(data["row_ids"])
        if part[i] != "dev"
    ]
    return {**head, **decide(result["contrasts"]), **result}, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    require_freeze(args.lab_root)
    folders = [args.lab_root / RUN_DIR / f"shard-{i}" for i in range(N_ITEMS // SHARD_SIZE)]
    records = [r for f in folders if f.is_dir() for r in load_records(f)]
    states = np.concatenate([np.load(f / "states.npy") for f in folders if f.is_dir()])
    result, rows = analyse(records, states)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=args.lab_root,
        capture_output=True,
        text=True,
        check=False,
    )
    result["provenance"] = {
        "analysed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "analysis_commit": commit.stdout.strip(),
        "seeds": {
            "split": SPLIT_SEED,
            "bootstrap": BOOT_SEED,
            "folds": FOLD_SEED,
            "controls": CONTROL_SEED,
        },
        "resamples": RESAMPLES,
        "shuffles": SHUFFLES,
        "shards": {
            f.name: json.loads((f / "summary.json").read_text(encoding="utf-8"))
            for f in folders
            if f.is_dir()
        },
    }
    with (args.out / "pre-rel-002-analysis.json").open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    if rows:
        with (args.out / "pre-rel-002-predictions.jsonl").open("x", encoding="utf-8") as handle:
            handle.writelines(json.dumps(r) + "\n" for r in rows)
    print(result["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
