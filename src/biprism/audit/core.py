"""Records, calibration and policy of the audit. Numpy only."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any

import numpy as np

from biprism.core.metrics import auroc, brier, ece
from biprism.core.models import LogisticRidge, group_folds, oof_predict
from biprism.core.selective import (
    coverage_at_accuracy,
    risk_coverage,
    threshold_at_accuracy,
    wilson_lower,
)
from biprism.rag.store import read_jsonl
from biprism.rag.text_es import is_abstention_es
from biprism.runner.config import RunnerError

SCHEMA = 1
LABELS = ("correct", "incorrect", "ambiguous")
SHORT = {"c": "correct", "i": "incorrect", "a": "ambiguous"}
MIN_ROWS = 50  # labelled answers in each part
MIN_CLASS = 10  # correct and incorrect answers in each part
FOLDS = 5
DECISIONS = ("accept", "review", "abstained")


def load_records(path: Path) -> list[dict[str, Any]]:
    """Validated records. ``abstained`` is detected from the text when it is not given."""
    rows, seen = [], set()
    for n, raw in enumerate(read_jsonl(path), start=1):
        if not isinstance(raw, dict) or not isinstance(raw.get("id"), str) or not raw["id"]:
            raise RunnerError(f"record {n}: 'id' must be a non-empty string")
        where = f"record {raw['id']!r}"
        if raw["id"] in seen:
            raise RunnerError(f"{where} appears twice")
        seen.add(raw["id"])
        if not isinstance(raw.get("answer"), str):
            raise RunnerError(f"{where}: 'answer' must be text")
        label = raw.get("label") or None
        if label is not None and label not in LABELS:
            raise RunnerError(f"{where}: label must be one of {', '.join(LABELS)}")
        signals = raw.get("signals") or {}
        if not isinstance(signals, dict):
            raise RunnerError(f"{where}: 'signals' must be an object")
        for name, value in signals.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
            ):
                raise RunnerError(f"{where}: signal {name!r} is not a finite number")
        silent = raw.get("abstained")
        if silent is None:
            silent = not raw["answer"].strip() or is_abstention_es(raw["answer"])
        rows.append(
            {
                **raw,
                "label": label,
                "signals": signals,
                "abstained": bool(silent),
                "group": str(raw.get("group") or raw["id"]),
            }
        )
    if not rows:
        raise RunnerError("there are no records")
    return rows


def _safe_cell(text: str) -> str:
    """Spreadsheets run a cell that starts like a formula; a leading quote keeps it as text."""
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def write_sheet(rows: list[dict], path: Path, seed: int) -> int:
    """CSV for a human labeller: random order, no signals. Returns the number of rows."""
    todo = [r for r in rows if not r["abstained"]]
    order = np.random.default_rng(seed).permutation(len(todo))
    try:
        with path.open("x", encoding="utf-8-sig", newline="") as handle:
            out = csv.writer(handle, delimiter=";")
            out.writerow(["id", "question", "reference", "answer", "label (c/i/a)"])
            for i in order:
                r = todo[i]
                cells = (r["id"], r.get("question", ""), r.get("reference", ""), r["answer"])
                out.writerow([*(_safe_cell(str(c)) for c in cells), ""])
    except FileExistsError as error:
        raise RunnerError(f"{path} exists; it is not replaced") from error
    return len(todo)


def read_sheet(path: Path) -> dict[str, str]:
    """Labels by id from the filled CSV. Empty labels are refused, not guessed.

    Excel on a Spanish Windows can save the file as cp1252, so that encoding is read too.
    """
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    out: dict[str, str] = {}
    for row in list(csv.reader(io.StringIO(text, newline=""), delimiter=";"))[1:]:
        if not row:
            continue
        key, code = row[0].removeprefix("'"), row[-1].strip().lower()
        label = SHORT.get(code, code)
        if label not in LABELS:
            raise RunnerError(f"{path.name}: {key!r} has no valid label (c, i or a)")
        if key in out:
            raise RunnerError(f"{path.name}: {key!r} appears twice")
        out[key] = label
    return out


def merge_labels(rows: list[dict], labels: dict[str, str]) -> None:
    unknown = set(labels) - {r["id"] for r in rows}
    if unknown:
        raise RunnerError(f"the sheet has ids that are not in the records: {sorted(unknown)[:3]}")
    for r in rows:
        r["label"] = labels.get(r["id"], r["label"])


def signal_names(rows: list[dict]) -> list[str]:
    """Signals of the emitted answers. Every emitted answer must have the same ones."""
    names = sorted(rows[0]["signals"])
    for r in rows:
        if sorted(r["signals"]) != names:
            raise RunnerError(f"record {r['id']!r} does not have the signals {names}")
    if not names:
        raise RunnerError("the records have no signals")
    return names


def _matrix(rows: list[dict], names: list[str]) -> np.ndarray:
    return np.array([[float(r["signals"][n]) for n in names] for r in rows])


def _truth(rows: list[dict]) -> np.ndarray:
    return np.array([r["label"] == "correct" for r in rows], dtype=float)


def _groups(rows: list[dict]) -> np.ndarray:
    return np.array([r["group"] for r in rows])


def _check_size(rows: list[dict], part: str) -> None:
    y = _truth(rows) if rows else np.array([])
    good, bad = int(y.sum()), int(len(y) - y.sum())
    if len(rows) < MIN_ROWS or min(good, bad) < MIN_CLASS:
        raise RunnerError(
            f"the {part} part has {good} correct and {bad} incorrect answers; it needs at least "
            f"{MIN_ROWS} answers with {MIN_CLASS} of each kind"
        )


def pick_threshold(y: np.ndarray, score: np.ndarray, target: float) -> float | None:
    """Lowest score whose accepted answers have a 95% lower bound at the target.

    When the sample is too small for that, the measured accuracy is used instead. Such a threshold
    can still fail the evaluation, which is what decides the status.
    """
    safe = [
        p["threshold"]
        for p in risk_coverage(y, score)
        if wilson_lower(round(p["accuracy"] * p["accepted"]), p["accepted"]) >= target
    ]
    return min(safe) if safe else threshold_at_accuracy(y, score, target)


def fit(rows: list[dict], target: float, eval_share: float, seed: int) -> dict[str, Any]:
    """Fit on the calibration part, measure on the evaluation part.

    Groups are never split between the parts. The threshold comes from out-of-fold scores of the
    calibration part, so neither the score nor the threshold has seen an evaluation answer.
    """
    if not 0.5 <= target < 1:
        raise RunnerError("the target accuracy must be at least 0.5 and below 1")
    if not 0.2 <= eval_share <= 0.8:
        raise RunnerError("the evaluation share must be between 0.2 and 0.8")
    emitted = [r for r in rows if not r["abstained"]]
    missing = sum(r["label"] is None for r in emitted)
    if missing:
        raise RunnerError(f"{missing} emitted answers have no label")
    used = [r for r in emitted if r["label"] != "ambiguous"]
    names = signal_names(used) if used else []
    groups = sorted({r["group"] for r in used})
    order = np.random.default_rng(seed).permutation(len(groups))
    held = {groups[i] for i in order[: round(eval_share * len(groups))]}
    cal = [r for r in used if r["group"] not in held]
    ev = [r for r in used if r["group"] in held]
    _check_size(cal, "calibration")
    _check_size(ev, "evaluation")

    X, y, g = _matrix(cal, names), _truth(cal), _groups(cal)
    if any(y[np.setdiff1d(np.arange(len(y)), f)].min() == 1 for f in group_folds(g, FOLDS, seed)):
        raise RunnerError("the incorrect answers are in too few groups to cross-validate")
    model = LogisticRidge(1.0).fit(X, y)
    threshold = pick_threshold(y, oof_predict(X, y, g, 1.0, FOLDS, seed), target)

    ye, score = _truth(ev), model.predict_proba(_matrix(ev, names))
    keep = score >= (np.inf if threshold is None else threshold)
    accepted, hits = int(keep.sum()), int(ye[keep].sum())
    low = wilson_lower(hits, accepted)
    if threshold is None or accepted == 0:
        status = "NO_SAFE_THRESHOLD"
    elif low >= target:
        status = "CONFIRMED"
    elif hits / accepted >= target:
        status = "NOT_CONFIRMED"
    else:
        status = "BELOW_TARGET"

    single = {}
    for i, name in enumerate(names):
        sign = -1.0 if X[y == 1, i].mean() < X[y == 0, i].mean() else 1.0
        values = sign * _matrix(ev, [name])[:, 0]
        ranks = np.unique(values, return_inverse=True)[1] / max(len(values) - 1, 1)
        single[name] = {
            "auroc": auroc(ye, ranks),
            "coverage_at_target": coverage_at_accuracy(ye, values, target),
        }
    policy = {
        "schema": SCHEMA,
        "target_accuracy": target,
        "signals": names,
        "mean": model.mean_.tolist(),
        "scale": model.scale_.tolist(),
        "coef": model.coef_.tolist(),
        "intercept": model.intercept_,
        # A threshold that missed the target on new answers is not usable: everything is reviewed.
        "threshold": None if status == "BELOW_TARGET" else threshold,
        "status": status,
    }
    return {
        "policy": policy,
        "status": status,
        "target_accuracy": target,
        "seed": seed,
        "threshold": threshold,
        "counts": {
            "questions": len(rows),
            "abstained": len(rows) - len(emitted),
            "ambiguous": len(emitted) - len(used),
            "calibration": len(cal),
            "evaluation": len(ev),
        },
        "evaluation": {
            "accuracy_without_filter": float(ye.mean()),
            "accepted": accepted,
            "accepted_correct": hits,
            "coverage": accepted / len(ev),
            "accuracy": hits / accepted if accepted else None,
            "accuracy_low": low if accepted else None,
            "errors_without_filter": int((1 - ye).sum()),
            "errors_accepted": accepted - hits,
            "auroc": auroc(ye, score),
            "brier": brier(ye, score),
            "ece": ece(ye, score),
        },
        "single_signals": single,
        "curve": risk_coverage(ye, score),
    }


def _numbers(value: Any, n: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == n
        and all(isinstance(v, int | float) and math.isfinite(v) for v in value)
    )


def check_policy(policy: Any) -> dict[str, Any]:
    if not isinstance(policy, dict) or policy.get("schema") != SCHEMA:
        raise RunnerError(f"the policy file is not a Biprism Audit policy (schema {SCHEMA})")
    names = policy.get("signals")
    ok = isinstance(names, list) and names and all(isinstance(n, str) for n in names)
    ok = ok and all(_numbers(policy.get(k), len(names)) for k in ("mean", "scale", "coef"))
    ok = ok and all(v > 0 for v in policy["scale"]) and _numbers([policy.get("intercept")], 1)
    ok = ok and (policy.get("threshold") is None or _numbers([policy["threshold"]], 1))
    if not ok:
        raise RunnerError("the policy file is damaged")
    return policy


def apply(policy: dict[str, Any], rows: list[dict]) -> list[dict[str, Any]]:
    """One decision per record. Without a safe threshold every answer goes to review."""
    names, cut = policy["signals"], policy["threshold"]
    out = []
    for r in rows:
        if r["abstained"]:
            out.append({"id": r["id"], "decision": "abstained", "score": None})
            continue
        missing = [n for n in names if n not in r["signals"]]
        if missing:
            raise RunnerError(f"record {r['id']!r} has no signal {missing[0]!r}")
        x = (_matrix([r], names)[0] - policy["mean"]) / np.array(policy["scale"])
        z = float(np.clip(x @ np.array(policy["coef"]) + policy["intercept"], -35, 35))
        p = 1.0 / (1.0 + math.exp(-z))
        take = cut is not None and p >= cut
        out.append({"id": r["id"], "decision": "accept" if take else "review", "score": p})
    return out
