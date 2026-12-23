"""Descriptive scores that PRE-MIS-006 asked for and its analysis file does not hold.

Brier, AUROC, ECE, the risk-coverage curve and coverage at 90% for each predictor, on the frozen
split and models, plus P(True) (the model's own yes/no on its greedy answer) as a further baseline.
Descriptive only: the verdicts of H1a and H1b do not change. It needs the laboratory run folder.

    python -m biprism.mis6_scores ptrue  --lab-root <lab>                      # GPU, 5,000 short passes
    python -m biprism.mis6_scores scores --lab-root <lab> --entailment-dir <d> --out <new.json>

``scores`` first recomputes the two frozen gains. If they differ from the stored analysis by more
than 1e-6 it stops, so a wrong input or split cannot produce a table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from biprism.core.metrics import auroc, brier, ece
from biprism.core.selective import coverage_at_accuracy, risk_coverage
from biprism.mis5_stage2 import _choose_c, _fit_logistic, cluster_bootstrap_gain, split_groups
from biprism.mis6_analysis import BOOT_SEED, SPLIT_SEED

RUN_DIR = Path("experiments") / "Runs" / "mis6-line1"
PTRUE = "ptrue.jsonl"
CURVE_GRID = np.round(np.arange(0.05, 1.0001, 0.05), 2)


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def predictor_scores(y_wrong: np.ndarray, p_wrong: np.ndarray) -> dict:
    """Scores of one predictor of an incorrect answer. The curve accepts the lowest risk first."""
    right = 1.0 - y_wrong
    points = risk_coverage(right, 1.0 - p_wrong)
    coverage = np.array([p["coverage"] for p in points])
    curve = []
    for target in CURVE_GRID:
        point = points[min(int(np.searchsorted(coverage, target - 1e-9)), len(points) - 1)]
        curve.append({"coverage": point["coverage"], "risk": 1.0 - point["accuracy"]})
    return {
        "brier": brier(y_wrong, p_wrong),
        "auroc": auroc(y_wrong, p_wrong),
        "ece": ece(y_wrong, p_wrong),
        "coverage_at_90": coverage_at_accuracy(right, 1.0 - p_wrong, 0.9),
        "risk_coverage": curve,
    }


def score_table(arrays: dict, ptrue: np.ndarray | None = None) -> dict:
    """Fit every predictor as the frozen analysis does and score it on the held-out rows."""
    held = split_groups(arrays["groups"], seed=SPLIT_SEED)
    dev = ~held
    y, groups, m0, bb = arrays["y"], arrays["groups"], arrays["m0"], arrays["bb"]
    designs = {
        "M0": m0,
        "BB": bb,
        "M0+BB": np.hstack([m0, bb]),
        "M1": np.hstack([m0, arrays["readout"]]),
        "M1+BB": np.hstack([m0, bb, arrays["readout"]]),
    }
    if ptrue is not None:
        pt = np.asarray(ptrue, dtype=float)[:, None]
        designs["P(True)"] = pt
        designs["M0+BB+P(True)"] = np.hstack([m0, bb, pt])
        designs["M1+BB+P(True)"] = np.hstack([m0, bb, pt, arrays["readout"]])
    preds = {}
    for name, x in designs.items():
        c = _choose_c(x[dev], y[dev], groups[dev], multiclass=False)
        preds[name] = _fit_logistic(x[dev], y[dev], c).predict_proba(x[held])[:, 1]

    def gain(base: str, model: str) -> dict:
        g, lo, hi = cluster_bootstrap_gain(
            y[held], preds[base], preds[model], groups[held], seed=BOOT_SEED
        )
        return {"gain": g, "ci95": [lo, hi]}

    contrasts = {"H1a": gain("M0", "M1"), "H1b": gain("M0+BB", "M1+BB")}
    if ptrue is not None:
        contrasts["readout_beyond_ptrue"] = gain("M0+BB+P(True)", "M1+BB+P(True)")
    return {
        "status": "DESCRIPTIVE; the frozen verdicts do not change",
        "held_out_rows": int(held.sum()),
        "scores": {k: predictor_scores(y[held], p) for k, p in preds.items()},
        "contrasts": contrasts,
    }


def check_frozen(table: dict, stored: dict, tol: float = 1e-6) -> None:
    for name, field in (("H1a", "h1a_gain"), ("H1b", "h1b_gain")):
        got = table["contrasts"][name]["gain"]
        if abs(got - stored[field]) > tol:
            raise SystemExit(f"{name}: recomputed {got}, stored {stored[field]}; stopping")


def load_arrays(lab_root: Path, entailment_dir: str) -> tuple[dict, list[str]]:
    """Same inputs as ``mis6_analysis.run_analysis``. Also returns the kept row ids, in order."""
    from biprism.data import load_rows
    from biprism.line1_baselines import load_entailment
    from biprism.mis6_analysis import build, correctness_labels

    run_dir = lab_root / RUN_DIR
    records = _lines(run_dir / "answers.jsonl")
    ids = json.loads((run_dir / "activations" / "ids.json").read_text(encoding="utf-8"))["row_ids"]
    rows = load_rows("nqopen", lab_root / "dataset" / "NQ-Open" / "nq_open_all_v2.tsv")
    group_of = {r["row_id"]: r["group"] for r in rows}
    samples: dict[str, list[str]] = {}
    for r in records:
        if r["kind"] == "sample":
            samples.setdefault(r["row_id"], []).append(r["answer"])
    labels = correctness_labels(_lines(run_dir / "verdicts-J1.jsonl"))
    arrays = build(
        ids,
        {r["row_id"]: r["features"] for r in records if r["kind"] == "greedy"},
        np.load(run_dir / "activations" / "L17.npy"),
        labels,
        {i: group_of[i] for i in ids},
        samples,
        load_entailment(entailment_dir),
    )
    return arrays, [i for i in ids if labels.get(i) is not None]


def run_ptrue(lab_root: Path, device: str) -> int:
    """One forward pass per greedy answer with the frozen P(True) prompt. Written once."""
    from biprism.core.ptrue import ptrue_scores
    from biprism.data import load_rows
    from biprism.mis6_driver import DATASET_FILE, HF_ID, MODEL_DIR
    from biprism.modelio import load_model, make_encoder

    out = lab_root / RUN_DIR / PTRUE
    if out.exists():
        raise SystemExit("P(True) scores already exist; write-once")
    question = {r["row_id"]: r["question"] for r in load_rows("nqopen", lab_root / DATASET_FILE)}
    items = [
        {"row_id": r["row_id"], "question": question[r["row_id"]], "answer": r["answer"]}
        for r in _lines(lab_root / RUN_DIR / "answers.jsonl")
        if r["kind"] == "greedy"
    ]
    tokenizer, model = load_model(str(lab_root / MODEL_DIR), HF_ID, device=device)
    yes, no = (tokenizer.encode(w, add_special_tokens=False) for w in ("Yes", "No"))
    if len(yes) != 1 or len(no) != 1:
        raise SystemExit("Yes and No must be single tokens")
    scored = ptrue_scores(model, make_encoder(tokenizer, device), yes[0], no[0], items)
    with out.open("x", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(r) + "\n" for r in scored))
    return len(scored)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("ptrue", "scores"))
    parser.add_argument("--lab-root", required=True, type=Path)
    parser.add_argument("--entailment-dir")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.step == "ptrue":
        print(f"scored {run_ptrue(args.lab_root, args.device)} answers")
        return 0
    if not args.entailment_dir or not args.out:
        parser.error("scores needs --entailment-dir and --out")
    arrays, kept = load_arrays(args.lab_root, args.entailment_dir)
    path = args.lab_root / RUN_DIR / PTRUE
    ptrue = None
    if path.exists():
        by_id = {r["row_id"]: r["ptrue_logit"] for r in _lines(path)}
        ptrue = np.array([by_id[i] for i in kept])
    table = score_table(arrays, ptrue)
    stored = args.lab_root / RUN_DIR / "analysis.json"
    check_frozen(table, json.loads(stored.read_text(encoding="utf-8")))
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(table, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
