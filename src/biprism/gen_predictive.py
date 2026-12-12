"""PRE-GEN-001 predictive tier (G-P, G-D, G-S) from stored answer runs. CPU, numpy only.

A run directory made by ``run_gen_study answer`` holds answers.jsonl, vectors.npz (``last_{L}`` and
``prompt_last_{L}`` per layer), ptrue.jsonl and the same-model verdicts; the cross-model verdicts
sit beside the answers as ``answers.j1.jsonl``. Nothing here fits on an evaluation row.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from biprism import gen_study as gs
from biprism.analysis import OUTPUT_COLUMNS, refit_penalties
from biprism.final_eval import evaluate_heldout
from biprism.judge import read_verdicts
from biprism.metrics import paired_group_bootstrap


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def build_layer_arrays(
    rows: dict,
    run: str | Path,
    judge_path: str | Path,
    layer: int,
    ambiguous_as_incorrect: bool = False,
    adjudications: dict | None = None,
) -> dict:
    """Arrays for one side and one layer. Ambiguous verdicts are excluded and counted (or kept as
    incorrect for the sensitivity analysis); a row with an empty answer has no output features and
    is excluded and counted separately."""
    run = Path(run)
    records = _lines(run / "answers.jsonl")
    vectors = np.load(run / "vectors.npz")
    index = {rid: i for i, rid in enumerate(vectors["row_ids"].tolist())}
    verdicts = read_verdicts(judge_path)
    labels = {r["row_id"]: verdicts.get(r["row_id"], "ambiguous") for r in records}
    labels.update(adjudications or {})
    if ambiguous_as_incorrect:
        labels = {k: ("incorrect" if v == "ambiguous" else v) for k, v in labels.items()}
    ptrue = {r["row_id"]: r["ptrue_logit"] for r in _lines(run / "ptrue.jsonl")}
    usable = [r for r in records if "features" in r]
    keep = [r for r in usable if labels[r["row_id"]] in ("correct", "incorrect")]
    take = [index[r["row_id"]] for r in keep]
    return {
        "y": np.array([1.0 if labels[r["row_id"]] == "correct" else 0.0 for r in keep]),
        "groups": np.array([rows[r["row_id"]]["group"] for r in keep]),
        "output": np.array(
            [[r["features"][c] for c in OUTPUT_COLUMNS] + [ptrue[r["row_id"]]] for r in keep]
        ),
        "meta": np.array(
            [[r["features"]["n_answer_tokens"], len(rows[r["row_id"]]["question"])] for r in keep]
        ),
        "internal": vectors[f"last_{layer}"][take],
        "question_state": vectors[f"prompt_last_{layer}"][take],
        "docs": [rows[r["row_id"]]["question"] + " || " + r["answer"] for r in keep],
        "excluded_ambiguous": len(usable) - len(keep),
        "excluded_empty": len(records) - len(usable),
        "row_ids": [r["row_id"] for r in keep],
    }


def share_from_predictions(test: dict, preds: dict, resamples: int, seed: int) -> dict:
    """G-S from the held-out predictions of one layer (see ``gen_study.share_before_answer``)."""
    y = np.asarray(test["y"], float)
    out, fused = preds["output"], preds["fused"]
    qs = preds["output_plus_question_state"]
    full = (y - out) ** 2 - (y - fused) ** 2
    remaining = (y - qs) ** 2 - (y - fused) ** 2
    if full.mean() <= 0:
        return {"share": None, "label": "undefined (no gain to split)"}
    _, inverse = np.unique(np.asarray(test["groups"]), return_inverse=True)
    n_blocks = int(inverse.max()) + 1
    picks = np.random.default_rng(seed).integers(0, n_blocks, (resamples, n_blocks))
    return gs.share_before_answer(full, remaining, inverse, picks)


def predictive_unit(
    dev: dict,
    test: dict,
    test_sens: dict | None,
    sug: float,
    resamples: int,
    seed: int = 42,
    extra_level: float | None = None,
    a_max: float = 0.05,
    a_soft: float | None = None,
) -> dict:
    """The H1 rule for one model, dataset, layer and judge label, plus the share of the gain."""
    frozen = refit_penalties(dev)
    result = evaluate_heldout(
        dev,
        test,
        frozen,
        sug=sug,
        resamples=resamples,
        seed=seed,
        test_sens=test_sens,
        a_max=a_max,
        return_predictions=True,
    )
    preds = result.pop("predictions")
    _apply_soft_ambiguity(result, sug, a_soft if a_soft is not None else a_max)
    result["excluded_ambiguous"] = {
        "development": dev["excluded_ambiguous"],
        "evaluation": test["excluded_ambiguous"],
    }
    result["excluded_empty"] = {
        "development": dev["excluded_empty"],
        "evaluation": test["excluded_empty"],
    }
    result["share_before_answer"] = share_from_predictions(test, preds, resamples, seed)
    if extra_level is not None:
        result["primary_contrast_at_extra_level"] = paired_group_bootstrap(
            np.asarray(test["y"], float),
            np.clip(preds["output"], 1e-6, 1 - 1e-6),
            np.clip(preds["fused"], 1e-6, 1 - 1e-6),
            np.asarray(test["groups"]),
            resamples=resamples,
            seed=seed,
            extra_level=extra_level,
        )
    return result


def analyse_model(
    rows: dict,
    dev_run: str,
    dev_judge: str,
    eval_run: str,
    eval_judge: str,
    layers: list[int],
    primary_layer: int,
    sug: float,
    resamples: int,
    n_depth_tests: int,
    a_max: float = 0.05,
    a_soft: float | None = None,
) -> dict:
    """One model, one dataset, one judge label: the primary layer carries the decision; every
    other layer is the depth profile (descriptive)."""
    units: dict[int, dict] = {}
    for layer in layers:
        dev = build_layer_arrays(rows, dev_run, dev_judge, layer)
        test = build_layer_arrays(rows, eval_run, eval_judge, layer)
        sens = build_layer_arrays(rows, eval_run, eval_judge, layer, ambiguous_as_incorrect=True)
        units[layer] = predictive_unit(
            dev,
            test,
            sens,
            sug,
            resamples,
            extra_level=0.05 / n_depth_tests,
            a_max=a_max,
            a_soft=a_soft,
        )
    profile = gs.depth_profile(
        {layer: u["primary_contrast_at_extra_level"]["ci_low_extra"] for layer, u in units.items()},
        n_depth_tests,
    )
    primary = units[primary_layer]
    return {
        "primary_layer": primary_layer,
        "decision": primary["decision"],
        "decision_reason": primary["decision_reason"],
        "share_before_answer": primary["share_before_answer"],
        "depth_profile": profile,
        "units": {str(k): v for k, v in units.items()},
    }


def _apply_soft_ambiguity(result: dict, sug: float, soft: float) -> None:
    """Between the soft and the hard limit of ambiguous verdicts the decision stands only if the
    primary contrast computed with ambiguous counted as incorrect reaches the same decision."""
    share = result["validity"]["ambiguous_share"]
    sens = result.get("sensitivity_ambiguous_as_incorrect")
    if result["decision"] == "inconclusive" or share <= soft or sens is None:
        return
    supported_main = result["decision"] == "supported"
    supported_sens = sens["contrast_output_minus_fused_brier"]["ci_low"] > sug
    result["soft_ambiguity"] = {
        "share": share,
        "soft_limit": soft,
        "supported_with_ambiguous_as_incorrect": supported_sens,
    }
    if supported_main != supported_sens:
        result["decision"] = "inconclusive"
        result["decision_reason"] = (
            f"ambiguous share {share:.3f} above {soft}: the decision does not hold with "
            "ambiguous counted as incorrect"
        )
