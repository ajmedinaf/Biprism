"""Holm correction over the confirmatory contrasts of all studies, from stored intervals.

    python scripts/multiplicity.py            # writes docs/validation/multiplicity.json

Post hoc. Each p-value is one-sided and uses a normal approximation: the standard error is the width
of the 95% interval divided by 3.92. The null of a gain is "at most 0.01"; the null of a bounded
negative is "at least the tolerance". Standard library only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

VAL = Path(__file__).resolve().parents[1] / "docs" / "validation"
LAB = "lab/experiments/"


def load(name: str):
    return json.loads((VAL / name).read_text(encoding="utf-8"))


def p_above(estimate: float, low: float, high: float, null: float) -> float:
    z = (estimate - null) / ((high - low) / 3.92)
    return 0.5 * math.erfc(z / math.sqrt(2))


def contrasts() -> dict[str, float]:
    """One-sided p-value of every confirmatory contrast that has an interval."""
    out: dict[str, float] = {}

    def gain(name: str, estimate: float, low: float, high: float, null: float = 0.01) -> None:
        out[name] = p_above(estimate, low, high, null)

    key = "primary_contrast_output_minus_fused_brier"
    for study in load("prior-studies-h1.json")["studies"]:
        d = study["primary"]
        gain(study["id"], d["estimate"], d["ci_low"], d["ci_high"])
    d = load(LAB + "Runs/exp017-heldout-nqopen/heldout.json")[key]
    gain("study-3-nqopen", d["estimate"], d["ci_low"], d["ci_high"])
    for path in sorted((VAL / LAB / "Results/gen").glob("pred-*-j1.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        d = result["units"][str(result["primary_layer"])][key]
        gain(path.stem, d["estimate"], d["ci_low"], d["ci_high"])
    six = load("mis6-line1-analysis.json")
    for h in ("h1a", "h1b"):
        gain(f"PRE-MIS-006 {h}", six[f"{h}_gain"], *six[f"{h}_ci95"])
    causal = load(LAB + "Runs/causal1-result.json")
    for name, target in causal["targets"].items():
        d = target["D"]
        width = (d["lo95"], d["hi95"])
        tau = causal["tau"]
        inside = p_above(-d["estimate"], -width[1], -width[0], -tau)
        out[f"PRE-CAUSAL-001 {name}"] = max(inside, p_above(d["estimate"], *width, -tau))
    d = load(LAB + "Results/mis/mis2-result.json")["unit"][key]
    gain("PRE-MIS-002", d["estimate"], d["ci_low"], d["ci_high"])
    one = load("mis4-stage1-analysis.json")
    gain("PRE-MIS-004 stage 1", one["H1_gain_M0_minus_M1"], *one["H1_ci95"])
    qwen = load("mis7-second-model.json")
    gain("PRE-MIS-007", qwen["gain_M1"], *qwen["gain_M1_ci95"])
    for corpus, r in load("pre-rag-001-analysis-final.json")["results"].items():
        d = r["decisive_coverage"]
        gain(f"PRE-RAG-001 {corpus}", d["gain"], d["ci_low"], d["ci_high"], 0.0)
    return out


def holm(p: dict[str, float]) -> dict[str, float]:
    adjusted, running = {}, 0.0
    for rank, name in enumerate(sorted(p, key=p.__getitem__)):
        running = max(running, min(1.0, (len(p) - rank) * p[name]))
        adjusted[name] = running
    return adjusted


def result() -> dict:
    p = contrasts()
    adjusted = holm(p)
    return {
        "status": "POST HOC; not preregistered; changes no verdict",
        "method": "Holm over all listed contrasts; one-sided; normal approximation",
        "contrasts_in_family": len(p),
        "pass_at_0.05": sum(v < 0.05 for v in adjusted.values()),
        "contrasts": {
            n: {"p": float(f"{p[n]:.3g}"), "p_holm": float(f"{adjusted[n]:.3g}")} for n in p
        },
    }


if __name__ == "__main__":
    text = json.dumps(result(), indent=2) + "\n"
    (VAL / "multiplicity.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)
