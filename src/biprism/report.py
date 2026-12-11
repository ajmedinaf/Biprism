"""Rebuild the main tables and figures of the closure report from pinned result files.

Reads only stored result files (JSON), after checking each against the SHA-256 recorded in a pins
file. Computes nothing that the studies did not compute except two descriptive aggregates that
are labelled as such: the fixed-effect pool of the three H1 studies (as in ``combine``) and the
same pool without the NQ-Open study. Standard library plus ``biprism.combine``; figures are plain
SVG. Writes every output once and refuses to overwrite.

    python -m biprism.report --repo-root REPO --lab-root LAB --pins PINS.json --out OUTDIR
    python -m biprism.report --repo-root REPO --lab-root LAB --write-pins PINS.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from xml.sax.saxutils import escape

from biprism import combine

PIN_GLOBS = (
    ("lab", "experiments/Results/gen", "pred-*.json"),
    ("lab", "experiments/Results/gen", "steer-*.json"),
    ("lab", "experiments/Results/gen", "conclusion*.json"),
    ("lab", "experiments/Runs", "causal1-result.json"),
    ("lab", "experiments/Runs/exp017-heldout-nqopen", "heldout.json"),
    ("lab", "experiments/Runs/exp017-heldout-nqopen", "combined.json"),
    ("lab", "experiments/Results/mis", "mis*-result.json"),
    ("repo", "docs/validation", "prior-studies-h1.json"),
)


class ReportError(RuntimeError):
    """Raised when a pinned artifact is missing or changed."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _base(role: str, repo: Path, lab: Path) -> Path:
    return repo if role == "repo" else lab


def make_pins(repo: Path, lab: Path) -> dict:
    pins = []
    for role, folder, pattern in PIN_GLOBS:
        for path in sorted((_base(role, repo, lab) / folder).glob(pattern)):
            pins.append(
                {
                    "base": role,
                    "path": path.relative_to(_base(role, repo, lab)).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    if not pins:
        raise ReportError("no artifact found to pin")
    return {"note": "SHA-256 of the result files the report is rebuilt from", "pins": pins}


def verify_pins(pins: dict, repo: Path, lab: Path) -> list[Path]:
    """Check every pinned file; return their paths or raise with every problem found."""
    problems, paths = [], []
    for pin in pins["pins"]:
        path = _base(pin["base"], repo, lab) / pin["path"]
        if not path.is_file():
            problems.append(f"missing: {pin['path']}")
        elif sha256_file(path) != pin["sha256"]:
            problems.append(f"changed: {pin['path']}")
        else:
            paths.append(path)
    if problems:
        raise ReportError("; ".join(problems))
    return paths


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ tables


def reliability_rows(paths: list[Path]) -> tuple[list[dict], list[dict]]:
    """Primary contrasts per unit, and the baseline table of every unit (primary layer)."""
    units, baselines = [], []
    for path in sorted(p for p in paths if p.name.startswith("pred-")):
        data = _load(path)
        unit = data["units"][str(data["primary_layer"])]
        c = unit["primary_contrast_output_minus_fused_brier"]
        q = unit["secondary_contrasts"].get("output_plus_question_state_minus_fused", {})
        share = data["share_before_answer"]
        name = data["model"], data["dataset"], data["label"]
        units.append(
            {
                "model": name[0],
                "dataset": name[1],
                "label": name[2],
                "layer": data["primary_layer"],
                "decision": data["decision"],
                "estimate": c["estimate"],
                "ci_low": c["ci_low"],
                "ci_high": c["ci_high"],
                "n_test": unit["n_test"],
                "ambiguous_share": unit["validity"]["ambiguous_share"],
                "question_state_gap": q.get("estimate"),
                "share_before_answer": share.get("share"),
                "reason": data["decision_reason"],
            }
        )
        for predictor, vals in unit["table"].items():
            baselines.append(
                {
                    "model": name[0],
                    "dataset": name[1],
                    "label": name[2],
                    "predictor": predictor,
                    "brier": vals["brier"],
                    "auroc": vals["auroc"],
                    "ece": vals["ece"],
                }
            )
    return units, baselines


def h1_pooling(prior: dict, nq_heldout: dict) -> list[dict]:
    """The three H1 studies, the recorded fixed-effect pool and the pool without NQ-Open
    (descriptive, post hoc; standard errors from the intervals as in ``combine``)."""
    studies = [(s["id"], s["primary"]) for s in prior["studies"]]
    c = nq_heldout["primary_contrast_output_minus_fused_brier"]
    studies.append(
        (
            "study-3-nqopen",
            {"estimate": c["estimate"], "ci_low": c["ci_low"], "ci_high": c["ci_high"]},
        )
    )

    def pool(items):
        eff = [p["estimate"] for _, p in items]
        se = [combine.se_from_interval(p["ci_low"], p["ci_high"]) for _, p in items]
        return combine.fixed_effect(eff, se)

    full = pool(studies)
    total = sum(full["weights"])
    rows = [
        {
            "row": name,
            "estimate": p["estimate"],
            "ci_low": p["ci_low"],
            "ci_high": p["ci_high"],
            "weight_share": w / total,
        }
        for (name, p), w in zip(studies, full["weights"], strict=True)
    ]
    rows.append({"row": "pooled, three studies (fixed effect)", **_pool_fields(full)})
    rows.append(
        {
            "row": "pooled without NQ-Open (descriptive, post hoc)",
            **_pool_fields(pool([s for s in studies if s[0] != "study-3-nqopen"])),
        }
    )
    return rows


def _pool_fields(fe: dict) -> dict:
    return {
        "estimate": fe["estimate"],
        "ci_low": fe["ci_low"],
        "ci_high": fe["ci_high"],
        "weight_share": None,
    }


def mis_rows(paths: list[Path]) -> list[dict]:
    """Line-2 results (PRE-MIS-00x): gates, population and the primary contrast."""
    rows = []
    for path in sorted(p for p in paths if p.name.startswith("mis")):
        data = _load(path)
        unit = data.get("unit") or {}
        c = unit.get("primary_contrast_output_minus_fused_brier", {})
        q = unit.get("secondary_contrasts", {}).get("output_plus_question_state_minus_fused", {})
        pop = data.get("population", {})
        rows.append(
            {
                "study": data["study"],
                "status": data["decision"]["status"],
                "reason": data["decision"]["reason"],
                "eligible_rows": pop.get("eligible"),
                "n_test": unit.get("n_test"),
                "estimate": c.get("estimate"),
                "ci_low": c.get("ci_low"),
                "ci_high": c.get("ci_high"),
                "question_state_gap": q.get("estimate"),
                "wrong_rate_a": data["gates"]["manipulation"].get("wrong_rate_a"),
                "wrong_rate_b": data["gates"]["manipulation"].get("wrong_rate_b"),
            }
        )
    return rows


def causal_rows(paths: list[Path]) -> list[dict]:
    """One row per target of every steering or ablation result file (PRE-CAUSAL-001 and
    PRE-GEN-001 are kept apart by the ``study`` column)."""
    rows = []
    for path in sorted(p for p in paths if p.name.startswith(("steer-", "causal1-result"))):
        data = _load(path)
        study = "PRE-CAUSAL-001" if path.name.startswith("causal1") else "PRE-GEN-001"
        stem = path.stem
        for target, t in data["targets"].items():
            d = t.get("D")
            rows.append(
                {
                    "study": study,
                    "file": path.name,
                    "model": data.get("model", "G4"),
                    "claim": data.get("claim", "PRE-CAUSAL-001"),
                    "judge": data.get("label", "j0"),
                    "unit_verdict": data["verdict"],
                    "target": target,
                    "label": t["label"],
                    "estimate": d["estimate"] if d else None,
                    "ci_low": d["lo95"] if d else None,
                    "ci_high": d["hi95"] if d else None,
                    "validity_problems": "; ".join(t.get("validity_problems") or []),
                    "with_controls": stem.endswith("-controls"),
                }
            )
    return rows


# ------------------------------------------------------------------ output


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _write_md(path: Path, title: str, rows: list[dict]) -> None:
    cols = list(rows[0])
    lines = [f"# {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r[c]).replace("|", "/") for c in cols) + " |")
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")


def forest_svg(rows: list[dict], title: str, xlabel: str, refs: list[tuple[float, str]]) -> str:
    """Horizontal interval plot: one row per item (label, estimate, ci_low, ci_high, group)."""
    left, right, top, step = 300, 30, 40, 18
    width = 900
    height = top + step * len(rows) + 50
    lo = min([r["ci_low"] for r in rows] + [x for x, _ in refs])
    hi = max([r["ci_high"] for r in rows] + [x for x, _ in refs])
    pad = (hi - lo) * 0.05 or 0.01
    lo, hi = lo - pad, hi + pad

    def x(v: float) -> float:
        return left + (v - lo) / (hi - lo) * (width - left - right)

    colors = {}
    palette = ["#1f6feb", "#c2410c", "#15803d", "#6d28d9", "#525252"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        'font-family="sans-serif" font-size="11">',
        f'<text x="10" y="20" font-size="13" font-weight="bold">{escape(title)}</text>',
    ]
    for value, label in refs:
        parts.append(
            f'<line x1="{x(value):.1f}" y1="{top - 8}" x2="{x(value):.1f}" y2="{height - 40}" '
            'stroke="#888" stroke-dasharray="4 3"/>'
            f'<text x="{x(value):.1f}" y="{height - 26}" text-anchor="middle" fill="#555">{escape(label)}</text>'
        )
    for i, r in enumerate(rows):
        y = top + step * i + 8
        color = colors.setdefault(r.get("group", ""), palette[len(colors) % len(palette)])
        parts.append(
            f'<text x="{left - 8}" y="{y + 4}" text-anchor="end">{escape(str(r["label"]))}</text>'
            f'<line x1="{x(r["ci_low"]):.1f}" y1="{y}" x2="{x(r["ci_high"]):.1f}" y2="{y}" stroke="{color}" stroke-width="2"/>'
            f'<circle cx="{x(r["estimate"]):.1f}" cy="{y}" r="3.5" fill="{color}"/>'
        )
    parts.append(
        f'<text x="{(left + width - right) / 2:.0f}" y="{height - 6}" text-anchor="middle">{escape(xlabel)}</text>'
    )
    for k, (group, color) in enumerate(colors.items()):
        if group:
            parts.append(
                f'<text x="{width - right}" y="{20 + 13 * k}" text-anchor="end" fill="{color}">{escape(group)}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def rebuild(repo: Path, lab: Path, pins: dict, out: Path) -> dict:
    paths = verify_pins(pins, repo, lab)
    by_name = {p.name: p for p in paths}
    out.mkdir(parents=True, exist_ok=True)
    units, baselines = reliability_rows(paths)
    pooling = h1_pooling(_load(by_name["prior-studies-h1.json"]), _load(by_name["heldout.json"]))
    causal = causal_rows(paths)
    mis = mis_rows(paths)
    tables = {
        "reliability_units": ("Predictive units (primary layer, Brier gain of the readout)", units),
        "reliability_baselines": ("Baselines of every predictive unit (primary layer)", baselines),
        "h1_pooling": ("H1 studies and pools (fixed effect)", pooling),
        "causal_targets": ("Steering and ablation targets, by study", causal),
    }
    if mis:
        tables["line2_results"] = ("Line 2 (instructed objective) results", mis)
    written = []
    for name, (title, rows) in tables.items():
        _write_csv(out / f"{name}.csv", rows)
        _write_md(out / f"{name}.md", title, rows)
        written += [f"{name}.csv", f"{name}.md"]
    fig1 = [
        {
            "label": f"{r['model']} {r['dataset']} {r['label']} ({r['decision']})",
            "estimate": r["estimate"],
            "ci_low": r["ci_low"],
            "ci_high": r["ci_high"],
            "group": r["label"],
        }
        for r in units
    ]
    with (out / "figure_reliability.svg").open("x", encoding="utf-8") as handle:
        handle.write(
            forest_svg(
                fig1,
                "Brier gain of the readout over the output-side predictor",
                "gain (95% interval)",
                [(0.0, "0"), (0.01, "0.01")],
            )
        )
    fig2 = [
        {
            "label": f"{r['study'][4:9]} {r['model']}-{r['claim']} {r['judge']} {r['target']}",
            "estimate": r["estimate"],
            "ci_low": r["ci_low"],
            "ci_high": r["ci_high"],
            "group": r["judge"],
        }
        for r in causal
        if r["estimate"] is not None and not r["with_controls"]
    ]
    with (out / "figure_causal.svg").open("x", encoding="utf-8") as handle:
        handle.write(
            forest_svg(
                fig2,
                "Effect D of steering or ablation, by target",
                "D (95% interval)",
                [(-0.03, "-tau"), (0.0, "0"), (0.03, "+tau")],
            )
        )
    written += ["figure_reliability.svg", "figure_causal.svg"]
    summary = {
        "pins": len(pins["pins"]),
        "outputs": {n: sha256_file(out / n) for n in written},
    }
    with (out / "rebuild-report.json").open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="biprism.report")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--lab-root", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write-pins", help="write the pins file for the artifacts found (once)")
    group.add_argument("--pins", help="pins file to verify and rebuild from")
    parser.add_argument("--out", help="output folder (with --pins)")
    args = parser.parse_args(argv)
    repo, lab = Path(args.repo_root), Path(args.lab_root)
    if args.write_pins:
        target = Path(args.write_pins)
        if target.exists():
            raise SystemExit(f"{target} already exists")
        pins = make_pins(repo, lab)
        target.write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"pinned": len(pins["pins"])}))
        return 0
    if not args.out:
        raise SystemExit("--out is required with --pins")
    pins = json.loads(Path(args.pins).read_text(encoding="utf-8"))
    try:
        summary = rebuild(repo, lab, pins, Path(args.out))
    except (ReportError, FileExistsError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps({"pins": summary["pins"], "outputs": len(summary["outputs"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
