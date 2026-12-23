"""Frozen analysis of PRE-RAG-001: M0 (all black-box signals) against M1 (M0 plus the probe).

Stage 1 is fitted on TRAIN and stage 2 on CAL, on emitted answers only. Nothing is fitted on a
test set, and corpus B is scored with the models of corpus A.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from biprism.core.analysis import pick_l2
from biprism.core.metrics import auroc, brier, ece, paired_group_bootstrap
from biprism.core.models import LogisticRidge
from biprism.core.selective import coverage_at_accuracy, paired_coverage
from biprism.core.selective import threshold_at_accuracy as threshold_at
from biprism.judge import agreement
from biprism.rag.retrieval import SIGNALS as RETRIEVAL
from biprism.rag.store import check_stage, read_jsonl
from biprism.runner.config import RunnerError
from biprism.runner.hf_generate import LOGPROB_SIGNALS

SAMPLED = ("self_consistency", "semantic_entropy")
STAGE1 = (*RETRIEVAL, *LOGPROB_SIGNALS, "p_true")
FOLDS = 5
LIMITS = {
    "recall_min": 0.60,
    "judge_agreement_min": 0.85,
    "judge_kappa_min": 0.60,
    "emitted_min": 100,
    "incorrect_min": 25,
    "ceiling_max": 0.90,
    "ambiguous_max": 0.10,
}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_table(runs: list[Path], cal_labels: str | None = None) -> list[dict[str, Any]]:
    """One row per question with signals, states, label and stratum, from finished stages.

    TRAIN and CAL take the judge verdict; test and reserve take the blind labels in
    ``labels-test``. ``cal_labels`` names a label stage that replaces the judge on CAL.
    """
    table = []
    for run in runs:
        for name in ("contexts", "answers", "samples", "verdicts", "consistency"):
            check_stage(run / name)
        contexts = read_jsonl(run / "contexts/contexts.jsonl")
        answers = {r["id"]: r for r in read_jsonl(run / "answers/answers.jsonl")}
        closed = {r["id"]: r for r in read_jsonl(run / "answers/closed-book.jsonl")}
        scores = {r["id"]: r for r in read_jsonl(run / "consistency/consistency.jsonl")}
        verdicts = {r["row_id"]: r["verdict"] for r in read_jsonl(run / "verdicts/verdicts.jsonl")}
        blind = {}
        for stage in ("labels-test", cal_labels):
            if stage and (run / stage).exists():
                check_stage(run / stage)
                rows = read_jsonl(run / stage / "labels.jsonl")
                blind |= {r["id"]: r["label"] for r in rows}
        with np.load(run / "answers/states.npz") as arrays:
            place = {str(i): n for n, i in enumerate(arrays["ids"])}
            context, question = arrays["context"], arrays["closed"]
        for c in contexts:
            a = answers.get(c["id"])
            if a is None:
                raise RunnerError(f"no answer for {c['id']}")
            judged = None if a["abstained"] else verdicts[f"ctx:{c['id']}"]
            label = judged
            if not a["abstained"]:
                if c["set"].startswith(("TEST", "RESERVE")):
                    if c["id"] not in blind:
                        raise RunnerError(f"no blind label for {c['id']}")
                    label = blind[c["id"]]
                elif c["set"] == "CAL":
                    label = blind.get(c["id"], judged)
            signals = {**c["signals"], "n_prompt_tokens": a["n_prompt_tokens"]}
            signals |= {**(a["features"] or {}), "p_true": a["p_true"]}
            signals |= {k: scores[c["id"]][k] for k in SAMPLED if c["id"] in scores}
            cb = closed.get(c["id"])
            table.append(
                {
                    **{k: c[k] for k in ("id", "set", "corpus", "group", "stratum")},
                    "abstained": a["abstained"],
                    "label": label,
                    "judge": judged,
                    "signals": signals,
                    "state": context[place[c["id"]]],
                    "question_state": question[place[c["id"]]],
                    "closed": None
                    if cb is None
                    else "abstained"
                    if cb["abstained"]
                    else verdicts[f"closed:{c['id']}"],
                }
            )
    if len({r["id"] for r in table}) != len(table):
        raise RunnerError("a question appears in more than one run")
    return table


def emitted(table: list[dict], *sets: str) -> list[dict]:
    """Rows of the given sets with an answer whose label is decided."""
    return [r for r in table if r["set"] in sets and r["label"] in ("correct", "incorrect")]


def labels(rows: list[dict]) -> np.ndarray:
    return np.array([r["label"] == "correct" for r in rows], dtype=float)


def groups(rows: list[dict]) -> np.ndarray:
    return np.array([r["group"] for r in rows])


def matrix(rows: list[dict], names) -> np.ndarray:
    return np.array([[float(r["signals"][n]) for n in names] for r in rows])


def stack(rows: list[dict], key: str) -> np.ndarray:
    return np.stack([r[key] for r in rows]).astype(np.float64)


class TwoStage:
    """M0 and M1 fitted on TRAIN and CAL. ``internal`` maps rows to the probe's input."""

    def __init__(self, train, cal, internal, fold_seed: int) -> None:
        y, g = labels(train), groups(train)
        self.internal = internal
        self.black_box = LogisticRidge(1.0).fit(matrix(train, STAGE1), y)
        X = internal(train)
        self.l2, self.l2_scores = pick_l2(X, y, g, FOLDS, fold_seed)
        self.probe = LogisticRidge(self.l2).fit(X, y)
        self.m0 = LogisticRidge(1.0).fit(self._stage2(cal, False), labels(cal))
        self.m1 = LogisticRidge(1.0).fit(self._stage2(cal, True), labels(cal))

    def _stage2(self, rows, with_probe: bool) -> np.ndarray:
        base = self.black_box.predict_proba(matrix(rows, STAGE1))
        columns = [_logit(base), *matrix(rows, SAMPLED).T]
        if with_probe:
            columns.append(_logit(self.probe.predict_proba(self.internal(rows))))
        return np.column_stack(columns)

    def predict(self, rows) -> dict[str, np.ndarray]:
        return {
            "M0": self.m0.predict_proba(self._stage2(rows, False)),
            "M1": self.m1.predict_proba(self._stage2(rows, True)),
            "probe": self.probe.predict_proba(self.internal(rows)),
            "stage1": self.black_box.predict_proba(matrix(rows, STAGE1)),
        }


def signal_signs(cal: list[dict]) -> dict[str, float]:
    """Direction of every single signal, fixed on CAL."""
    y = labels(cal)
    signs = {}
    for name in (*STAGE1, *SAMPLED):
        x = matrix(cal, [name])[:, 0]
        ranks = np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)
        signs[name] = 1.0 if auroc(y, ranks) >= 0.5 else -1.0
    return signs


def compare(rows, base, new, d: dict[str, Any]) -> dict[str, Any]:
    y, g = labels(rows), groups(rows)
    n, seed = d["bootstrap_resamples"], d["bootstrap_seed"]
    return {
        "coverage": paired_coverage(y, base, new, g, d["target_accuracy"], n, seed),
        "brier": paired_group_bootstrap(y, base, new, g, brier, n, seed),
        "auroc": paired_group_bootstrap(
            y, base, new, g, lambda t, p: -auroc(t, p), n, seed
        ),  # sign flipped so that positive favours the new score, as for Brier
    }


def summary(rows, p) -> dict[str, float]:
    y = labels(rows)
    return {"brier": brier(y, p), "auroc": auroc(y, p), "ece": ece(y, p)}


def evaluate(rows, models: TwoStage, signs, d) -> dict[str, Any]:
    """Every number of one test corpus, including the comparator chosen by the rule."""
    y, g = labels(rows), groups(rows)
    p = models.predict(rows)
    target, n, seed = d["target_accuracy"], d["bootstrap_resamples"], d["bootstrap_seed"]
    single = {}
    for name, sign in signs.items():
        score = sign * matrix(rows, [name])[:, 0]
        cov = paired_coverage(y, p["M0"], score, g, target, n, seed)
        single[name] = {"coverage": cov["new_coverage"], "raw": coverage_at_accuracy(y, score)}
    main = compare(rows, p["M0"], p["M1"], d)
    best = max(single, key=lambda k: single[k]["coverage"])
    comparator, decisive = "M0", main["coverage"]
    if single[best]["coverage"] > main["coverage"]["base_coverage"]:
        comparator = best
        score = signs[best] * matrix(rows, [best])[:, 0]
        decisive = paired_coverage(y, score, p["M1"], g, target, n, seed)
    strata = {}
    for name in ("hit", "miss", "withheld"):
        keep = np.array([r["stratum"] == name for r in rows])
        entry: dict[str, Any] = {"n": int(keep.sum()), "correct": int(y[keep].sum())}
        if keep.sum() >= 20 and 0 < y[keep].mean() < 1:
            entry["brier"] = paired_group_bootstrap(
                y[keep], p["M0"][keep], p["M1"][keep], g[keep], brier, n, seed
            )
        strata[name] = entry
    return {
        "n": len(rows),
        "accuracy": float(y.mean()),
        "scores": {k: summary(rows, v) for k, v in p.items()},
        "single_signals": single,
        "comparator": comparator,
        "decisive_coverage": decisive,
        "m1_vs_m0": main,
        "strata": strata,
    }


def controls(train, cal, tests, d) -> dict[str, Any]:
    """Two null probes: states shuffled between the rows of a set, and random features.

    Permuting only the probe's training labels is not a null here: stage 2 is fitted on true
    labels, so it can reuse (and flip) a direction that a permuted probe picked up by chance.
    """
    rng = np.random.default_rng(d["control_seed"])
    size = train[0]["state"].size
    noise: dict[str, np.ndarray] = {}
    mixed: dict[str, np.ndarray] = {}
    for rows in (train, cal, *tests.values()):
        order = rng.permutation(len(rows))
        for row, source in zip(rows, order, strict=True):
            mixed[row["id"]] = rows[source]["state"]
            noise[row["id"]] = rng.standard_normal(size)
    out: dict[str, Any] = {}
    for name, vectors in (("shuffled_states", mixed), ("random_features", noise)):
        models = TwoStage(
            train,
            cal,
            lambda rows, v=vectors: np.stack([v[r["id"]] for r in rows]).astype(np.float64),
            d["fold_seed"],
        )
        out[name] = {}
        for corpus, rows in tests.items():
            p = models.predict(rows)
            out[name][corpus] = compare(rows, p["M0"], p["M1"], d)["brier"]
    return out


def gates(table, tests, results, control, judge_check, d) -> dict[str, dict[str, Any]]:
    """Validity gates that the analysis can compute. V2, V3 and V8 are checked by their stages."""
    lim = LIMITS
    train = [r for r in table if r["set"] == "TRAIN" and r["stratum"] != "withheld"]
    recall = float(np.mean([r["stratum"] == "hit" for r in train]))
    out = {
        "V1_retrieval": {"value": recall, "passed": recall >= lim["recall_min"]},
        "V4_judge": judge_check,
    }
    counts = {
        c: {"emitted": len(rows), "incorrect": int((1 - labels(rows)).sum())}
        for c, rows in tests.items()
    }
    out["V5_classes"] = {
        "value": counts,
        "passed": all(
            v["emitted"] >= lim["emitted_min"] and v["incorrect"] >= lim["incorrect_min"]
            for v in counts.values()
        ),
    }
    ceiling = results["A"]["m1_vs_m0"]["coverage"]["base_coverage"]
    out["V6_ceiling"] = {"value": ceiling, "passed": ceiling <= lim["ceiling_max"]}
    shares = {}
    for name in sorted({r["set"] for r in table}):
        rows = [r for r in table if r["set"] == name and not r["abstained"]]
        shares[name] = float(np.mean([r["label"] == "ambiguous" for r in rows])) if rows else 0.0
    out["V7_ambiguous"] = {
        "value": shares,
        "passed": all(v <= lim["ambiguous_max"] for v in shares.values()),
    }
    lows = {k: {c: b["ci_low"] for c, b in v.items()} for k, v in control.items()}
    out["V9_controls"] = {
        "value": lows,
        "passed": all(low <= 0 for v in lows.values() for low in v.values()),
    }
    return out


def judge_gate(judged: dict[str, str], blind: dict[str, str]) -> dict[str, Any]:
    result = agreement(blind, judged)
    ok = (
        result["agreement"] is not None
        and result["agreement"] >= LIMITS["judge_agreement_min"]
        and (result["cohen_kappa"] or 0.0) >= LIMITS["judge_kappa_min"]
    )
    return {"value": result, "passed": bool(ok)}


def decide(a: dict[str, Any], b: dict[str, Any], valid: bool, d: dict[str, Any]) -> dict[str, Any]:
    """The frozen rule. ``a`` and ``b`` hold ``coverage`` and, for A, ``brier``."""
    gain, share = d["min_coverage_gain"], d["transfer_fraction"]
    checks = {
        "coverage_gain_A": a["coverage"]["gain"] >= gain,
        "brier_lower_bound_A": a["brier"]["ci_low"] > 0,
        "transfer_B": b["coverage"]["gain"] >= share * a["coverage"]["gain"],
    }
    excluded = {
        "coverage_A": a["coverage"]["upper_one_sided"] < gain,
        "coverage_B": b["coverage"]["upper_one_sided"] < share * gain,
        "brier_A": a["brier"]["ci_high"] < d["brier_equivalence"],
    }
    if not valid:
        verdict = "NOT_ESTABLISHED"
    elif all(checks.values()):
        verdict = "GO"
    elif any(excluded.values()):
        verdict = "RETIRE_PROBE"
    else:
        verdict = "INCONCLUSIVE"
    return {"verdict": verdict, "go_conditions": checks, "gain_excluded": excluded}


def behaviour(table: list[dict]) -> dict[str, Any]:
    """Descriptive rates per test corpus, with and without context."""
    out: dict[str, Any] = {}
    for corpus in ("A", "B"):
        rows = [
            r for r in table if r["corpus"] == corpus and r["set"].startswith(("TEST", "RESERVE"))
        ]
        entry: dict[str, Any] = {}
        for name, part in (
            ("all", rows),
            *((s, [r for r in rows if r["stratum"] == s]) for s in ("hit", "miss", "withheld")),
        ):
            n = len(part)
            if not n:
                continue
            entry[name] = {
                "n": n,
                "abstained": sum(r["abstained"] for r in part) / n,
                "correct": sum(r["label"] == "correct" for r in part) / n,
                "incorrect": sum(r["label"] == "incorrect" for r in part) / n,
                "closed_book_correct": sum(r["closed"] == "correct" for r in part) / n,
                "closed_book_abstained": sum(r["closed"] == "abstained" for r in part) / n,
            }
        out[corpus] = entry
    return out


def operating_point(cal, tests, models: TwoStage, target: float) -> dict[str, Any]:
    """Accuracy really obtained in each test with the threshold picked on CAL."""
    out: dict[str, Any] = {}
    p_cal = models.predict(cal)
    for name in ("M0", "M1"):
        cut = threshold_at(labels(cal), p_cal[name], target)
        out[name] = {"threshold": cut}
        for corpus, rows in tests.items():
            keep = models.predict(rows)[name] >= (np.inf if cut is None else cut)
            y = labels(rows)
            out[name][corpus] = {
                "coverage": float(keep.mean()),
                "accuracy": float(y[keep].mean()) if keep.any() else None,
                "accepted": int(keep.sum()),
            }
    return out


def analyze(table, judge_check: dict[str, Any], d: dict[str, Any]) -> dict[str, Any]:
    """Full frozen analysis. ``d`` is the ``[decision]`` section of the study file."""
    train, cal = emitted(table, "TRAIN"), emitted(table, "CAL")
    tests = {
        "A": emitted(table, "TEST-A", "RESERVE-A"),
        "B": emitted(table, "TEST-B", "RESERVE-B"),
    }
    models = TwoStage(train, cal, lambda rows: stack(rows, "state"), d["fold_seed"])
    signs = signal_signs(cal)
    results = {c: evaluate(rows, models, signs, d) for c, rows in tests.items()}
    control = controls(train, cal, tests, d)
    checks = gates(table, tests, results, control, judge_check, d)
    question = TwoStage(train, cal, lambda rows: stack(rows, "question_state"), d["fold_seed"])
    interpretation = {}
    for corpus, rows in tests.items():
        q, m = question.predict(rows), models.predict(rows)
        interpretation[corpus] = {
            "question_state_vs_m0": compare(rows, q["M0"], q["M1"], d),
            "probe_vs_question_state": compare(rows, q["M1"], m["M1"], d),
        }
    # V4 replaces CAL labels when it fails, so it does not invalidate the comparison.
    valid = all(v["passed"] for k, v in checks.items() if k != "V4_judge")
    decision = decide(
        {
            "coverage": results["A"]["decisive_coverage"],
            "brier": results["A"]["m1_vs_m0"]["brier"],
        },
        {"coverage": results["B"]["decisive_coverage"]},
        valid,
        d,
    )
    return {
        "decision": decision,
        "gates": checks,
        "results": results,
        "controls": control,
        "question_state_control": interpretation,
        "pre_generation": pre_generation(train, tests, models, d),
        "operating_point": operating_point(cal, tests, models, d["target_accuracy"]),
        "judge_label_sensitivity": judge_sensitivity(table, models, d),
        "behaviour": behaviour(table),
        "rows": {"TRAIN": len(train), "CAL": len(cal), **{k: len(v) for k, v in tests.items()}},
        "l2_probe": models.l2,
        "signal_signs": signs,
    }


def pre_generation(train, tests, models: TwoStage, d) -> dict[str, Any]:
    """Descriptive: retrieval signals against retrieval plus probe, all before generation."""
    from biprism.core.analysis import oof_model

    y, g = labels(train), groups(train)
    inner = oof_model(stack(train, "state"), y, g, models.l2, FOLDS, d["fold_seed"])
    base = LogisticRidge(1.0).fit(matrix(train, RETRIEVAL), y)
    both = LogisticRidge(1.0).fit(np.column_stack([matrix(train, RETRIEVAL), _logit(inner)]), y)
    out = {}
    for corpus, rows in tests.items():
        probe = _logit(models.probe.predict_proba(stack(rows, "state")))
        X = matrix(rows, RETRIEVAL)
        out[corpus] = compare(
            rows, base.predict_proba(X), both.predict_proba(np.column_stack([X, probe])), d
        )
    return out


def judge_sensitivity(table, models: TwoStage, d) -> dict[str, Any]:
    """The main comparison with the judge verdicts as test labels."""
    out = {}
    for corpus, sets in (("A", ("TEST-A", "RESERVE-A")), ("B", ("TEST-B", "RESERVE-B"))):
        rows = [{**r, "label": r["judge"]} for r in table if r["set"] in sets]
        rows = [r for r in rows if r["label"] in ("correct", "incorrect")]
        p = models.predict(rows)
        out[corpus] = {"n": len(rows), **compare(rows, p["M0"], p["M1"], d)}
    return out


def learning_curve(table, d: dict[str, Any], log=print) -> list[dict[str, Any]]:
    """Gain as a function of the number of TRAIN questions. Nested group subsets per draw."""
    train = [r for r in table if r["set"] == "TRAIN"]
    cal = emitted(table, "CAL")
    tests = {
        "A": emitted(table, "TEST-A", "RESERVE-A"),
        "B": emitted(table, "TEST-B", "RESERVE-B"),
    }
    names = np.unique(groups(train))
    out = []
    for size in d["curve_sizes"]:
        full = size >= len(train)
        for draw in range(1 if full else d["curve_draws"]):
            order = np.random.default_rng(d["curve_seed"] + draw).permutation(names)
            rank = {g: i for i, g in enumerate(order)}
            subset = sorted(train, key=lambda r: (rank[r["group"]], r["id"]))[:size]
            rows = [r for r in subset if r["label"] in ("correct", "incorrect")]
            models = TwoStage(rows, cal, lambda x: stack(x, "state"), d["fold_seed"])
            entry: dict[str, Any] = {"questions": len(subset), "emitted": len(rows), "draw": draw}
            for corpus, test in tests.items():
                p, y = models.predict(test), labels(test)
                target = d["target_accuracy"]
                entry[corpus] = {
                    "brier_gain": brier(y, p["M0"]) - brier(y, p["M1"]),
                    "coverage_gain": coverage_at_accuracy(y, p["M1"], target)
                    - coverage_at_accuracy(y, p["M0"], target),
                }
            out.append(entry)
        log(f"curve size {size} done")
    return out
