"""PRE-MIS-006 analysis (H1a and H1b, amendment 1). Pure logic; the lab run supplies the arrays.

- Label: correct (1) or incorrect (0) from the J1 verdict; ambiguous rows are excluded and their share is gated.
- Outcome predicted: incorrect (1 - correct), as in the earlier Line 1 studies.
- M0: output-side features of the greedy answer (``answers.output_features`` keys, sorted).
- Readout: layer-17 residual at the last prompt token.
- Black-box scores: self-consistency and semantic entropy over the k = 5 samples, with the primary equivalence.
- Held-out split (seed 20261227, groups), cluster bootstrap (seed 20261228, 2,000 resamples).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from biprism.line1_baselines import score_question
from biprism.mis5_stage2 import _choose_c, _fit_logistic, cluster_bootstrap_gain, split_groups
from biprism.mis6_judge import AMBIGUOUS_MAX

SPLIT_SEED = 20261227  # amendment 1 / revision 3
BOOT_SEED = 20261228
THRESHOLD = 0.01


def correctness_labels(verdicts: Sequence[dict]) -> dict[str, int | None]:
    out: dict[str, int | None] = {}
    for v in verdicts:
        out[v["row_id"]] = None if v["verdict"] == "ambiguous" else int(v["verdict"] == "correct")
    return out


def decide(lower_gain: float) -> str:
    """Supported when the lower 95% bound of the Brier gain is above THRESHOLD; else not supported."""
    return "supported" if lower_gain > THRESHOLD else "not supported"


def build(
    row_ids: Sequence[str],
    greedy_features: dict[str, dict],
    readout: np.ndarray,
    labels: dict[str, int | None],
    groups: dict[str, str],
    samples: dict[str, Sequence[str]],
    entails: Callable[[str, str], bool],
) -> dict:
    """Arrays for the analysis, on rows with a non-ambiguous label. Returns the gate and the arrays."""
    keep = [i for i, rid in enumerate(row_ids) if labels.get(rid) is not None]
    ambiguous = 1 - len(keep) / max(1, len(row_ids))
    if ambiguous > AMBIGUOUS_MAX:
        return {"gate_ok": False, "ambiguous_share": ambiguous}
    feat_keys = sorted(greedy_features[row_ids[keep[0]]].keys())
    m0, x, y, bb, g = [], [], [], [], []
    for i in keep:
        rid = row_ids[i]
        m0.append([greedy_features[rid][k] for k in feat_keys])
        x.append(readout[i])
        y.append(1 - labels[rid])  # predict incorrect
        scores = score_question(samples[rid], entails)
        bb.append([scores["self_consistency"], scores["semantic_entropy"]])
        g.append(groups[rid])
    return {
        "gate_ok": True,
        "ambiguous_share": ambiguous,
        "m0": np.asarray(m0, dtype=np.float64),
        "readout": np.asarray(x, dtype=np.float64),
        "y": np.asarray(y, dtype=np.float64),
        "bb": np.asarray(bb, dtype=np.float64),
        "groups": np.asarray(g),
        "feature_keys": feat_keys,
    }


def analyse(arrays: dict) -> dict:
    if not arrays["gate_ok"]:
        return {
            "decision_h1a": "cannot be established",
            "decision_h1b": "cannot be established",
            "reason": "ambiguous share above the limit",
            "ambiguous_share": arrays["ambiguous_share"],
        }
    held = split_groups(arrays["groups"], seed=SPLIT_SEED)
    dev = ~held
    y, groups = arrays["y"], arrays["groups"]

    def predict(features: np.ndarray) -> np.ndarray:
        c = _choose_c(features[dev], y[dev], groups[dev], multiclass=False)
        model = _fit_logistic(features[dev], y[dev], c)
        return model.predict_proba(features[held])[:, 1]

    m0 = arrays["m0"]
    bb = arrays["bb"]
    p_m0 = predict(m0)
    p_m1 = predict(np.hstack([m0, arrays["readout"]]))
    p_m0bb = predict(np.hstack([m0, bb]))
    p_m1bb = predict(np.hstack([m0, bb, arrays["readout"]]))
    g_a, lo_a, hi_a = cluster_bootstrap_gain(y[held], p_m0, p_m1, groups[held], seed=BOOT_SEED)
    g_b, lo_b, hi_b = cluster_bootstrap_gain(y[held], p_m0bb, p_m1bb, groups[held], seed=BOOT_SEED)
    return {
        "held_out_rows": int(held.sum()),
        "held_out_groups": int(len(np.unique(groups[held]))),
        "ambiguous_share": arrays["ambiguous_share"],
        "h1a_gain": g_a,
        "h1a_ci95": [lo_a, hi_a],
        "decision_h1a": decide(lo_a),
        "h1b_gain": g_b,
        "h1b_ci95": [lo_b, hi_b],
        "decision_h1b": decide(lo_b),
    }


def run_analysis(
    lab_root: Path, entailment_dir: str, run_dir_rel: Path = Path("experiments/Runs/mis6-line1")
) -> dict:
    """Lab-only end-to-end analysis of a completed PRE-MIS-006 run. Writes the analysis once.

    Needs: run-summary.json (completed), answers.jsonl, activations/L17.npy and ids.json, and
    verdicts-J1.jsonl from ``mis6_judge.run_judge``. Entailment comes from the pinned checkpoint at
    ``entailment_dir`` (downloaded at the frozen revision).
    """
    import json

    from biprism.data import load_rows
    from biprism.line1_baselines import load_entailment

    run_dir = lab_root / run_dir_rel
    summary = json.loads((run_dir / "run-summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed":
        raise SystemExit(f"run status is {summary['status']!r}; analysis refused")
    out = run_dir / "analysis.json"
    if out.exists():
        raise SystemExit("analysis already exists; write-once")
    records = [
        json.loads(line)
        for line in (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    verdicts = [
        json.loads(line)
        for line in (run_dir / "verdicts-J1.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    ids = json.loads((run_dir / "activations" / "ids.json").read_text(encoding="utf-8"))["row_ids"]
    readout = np.load(run_dir / "activations" / "L17.npy")
    rows = {
        r["row_id"]: r
        for r in load_rows("nqopen", lab_root / "dataset" / "NQ-Open" / "nq_open_all_v2.tsv")
    }

    greedy_features = {r["row_id"]: r["features"] for r in records if r["kind"] == "greedy"}
    samples: dict[str, list[str]] = {}
    for r in records:
        if r["kind"] == "sample":
            samples.setdefault(r["row_id"], []).append(r["answer"])
    groups = {rid: rows[rid]["group"] for rid in ids}
    labels = correctness_labels(verdicts)
    entails = load_entailment(entailment_dir)
    arrays = build(ids, greedy_features, readout, labels, groups, samples, entails)
    result = analyse(arrays)
    result["entailment_revision"] = "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7"
    with out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="PRE-MIS-006 analysis (lab only; writes analysis.json once)"
    )
    parser.add_argument("--lab-root", required=True, type=Path)
    parser.add_argument(
        "--entailment-dir", required=True, help="local copy of the pinned DeBERTa checkpoint"
    )
    args = parser.parse_args(argv)
    print(
        json.dumps(run_analysis(args.lab_root, args.entailment_dir), indent=2, ensure_ascii=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
