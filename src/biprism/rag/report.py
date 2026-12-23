"""Markdown report of the staged study. It restates recorded results only."""

from __future__ import annotations

from typing import Any


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _pts(b: dict[str, float]) -> str:
    return f"{100 * b['gain']:+.1f} [{100 * b['ci_low']:+.1f}, {100 * b['ci_high']:+.1f}]"


def _diff(b: dict[str, float]) -> str:
    return f"{b['estimate']:+.4f} [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]"


def render(study: str, r: dict[str, Any]) -> str:
    d = r["decision"]
    lines = [
        f"# {study}: result",
        "",
        f"**Verdict: {d['verdict']}**",
        "",
        "Intervals are 95% group-bootstrap intervals. Coverage is in percentage points of the "
        "emitted answers, at 90% accuracy.",
        "",
        "| Corpus | Emitted | Accuracy | Comparator | Coverage, comparator | Coverage, M1 | "
        "Coverage gain | Brier gain (M1 over M0) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c, v in r["results"].items():
        cov = v["decisive_coverage"]
        lines.append(
            f"| {c} | {v['n']} | {_pct(v['accuracy'])} | {v['comparator']} | "
            f"{_pct(cov['base_coverage'])} | {_pct(cov['new_coverage'])} | {_pts(cov)} | "
            f"{_diff(v['m1_vs_m0']['brier'])} |"
        )
    lines += ["", "| Rule | Met |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in d["go_conditions"].items()]
    lines += [f"| gain excluded: {k} | {v} |" for k, v in d["gain_excluded"].items()]
    lines += ["", "| Gate | Passed |", "|---|---|"]
    lines += [f"| {k} | {v['passed']} |" for k, v in r["gates"].items()]
    lines += ["", "| Corpus | Score | AUROC | Brier | ECE |", "|---|---|---|---|---|"]
    for c, v in r["results"].items():
        for name, s in v["scores"].items():
            lines.append(f"| {c} | {name} | {s['auroc']:.3f} | {s['brier']:.4f} | {s['ece']:.3f} |")
    lines += ["", "| Corpus | Single signal | Coverage |", "|---|---|---|"]
    for c, v in r["results"].items():
        ranked = sorted(v["single_signals"].items(), key=lambda kv: -kv[1]["coverage"])
        lines += [f"| {c} | {k} | {_pct(s['coverage'])} |" for k, s in ranked[:5]]
    lines += [
        "",
        "| Corpus | Stratum | Questions | Abstained | Correct | Incorrect | Closed-book correct |",
        "|---|---|---|---|---|---|---|",
    ]
    for c, strata in r["behaviour"].items():
        for name, s in strata.items():
            lines.append(
                f"| {c} | {name} | {s['n']} | {_pct(s['abstained'])} | {_pct(s['correct'])} | "
                f"{_pct(s['incorrect'])} | {_pct(s['closed_book_correct'])} |"
            )
    return "\n".join([*lines, ""])
