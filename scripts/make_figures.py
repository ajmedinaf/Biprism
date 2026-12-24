# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8", "numpy>=2,<3"]
# ///
"""Rebuild the figures from the result files in docs/validation/.

    uv run scripts/make_figures.py          # writes docs/figures/*.svg, *.pdf and *.png

Every plotted value is read from a JSON or JSONL file. Nothing is typed in or simulated.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # optional fonts
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "docs" / "validation"
LAB = VAL / "lab" / "experiments"
OUT = ROOT / "docs" / "figures"

# Teal is the readout under study, amber the comparison, grey baselines and controls.
TEAL, AMBER = "#0B7285", "#C26A1B"
INK, SOFT, MUTED = "#212529", "#495057", "#868E96"
AXIS, BAND = "#CED4DA", "#E9ECEF"

plt.rcParams.update(
    {
        "font.family": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": SOFT,
        "axes.labelsize": 8,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": SOFT,
        "ytick.labelcolor": SOFT,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "ytick.major.size": 0,
        "svg.fonttype": "path",  # the same glyphs for readers without the font
        "svg.hashsalt": "biprism",
        "pdf.fonttype": 42,  # TrueType: preprint servers reject or degrade Type 3 fonts
    }
)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def signed(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace("-", "−")


def interval_text(estimate: float, low: float, high: float) -> str:
    return f"{signed(estimate)} ({signed(low)} to {signed(high)})"


def head(fig, x: float, y: float, tag: str, title: str, *lines: str) -> None:
    """Panel heading at figure position (x, y): the finding, then what is measured."""
    inch = 1 / fig.get_figheight()
    fig.text(x, y, tag, fontsize=10.5, weight="bold", va="baseline")
    indent = x + 0.18 / fig.get_figwidth()
    fig.text(indent, y, title, fontsize=10.5, weight="semibold", va="baseline")
    for i, line in enumerate(lines):
        fig.text(indent, y - (0.18 + 0.14 * i) * inch, line, fontsize=7.6, color=MUTED)


def note(ax, text: str, xy, xytext, color: str = MUTED, ha: str = "left", **kw) -> None:
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        ha=ha,
        va="center",
        fontsize=7.6,
        color=INK,
        arrowprops={"arrowstyle": "-", "lw": 0.7, "color": color, "shrinkA": 2, "shrinkB": 3},
        **kw,
    )


def interval(ax, y: float, est: float, lo: float, hi: float, color: str) -> None:
    ax.plot([lo, hi], [y, y], color=color, lw=1.8, solid_capstyle="butt", zorder=3)
    for end in (lo, hi):
        ax.plot(end, y, "|", ms=7, mew=1.2, color=color, zorder=3)
    ax.plot(est, y, "o", ms=6, color=color, mec="white", mew=1.0, zorder=4)


def rows_axis(ax, positions, names) -> None:
    ax.set_yticks(positions, names)
    ax.spines["left"].set_visible(False)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


def figure_protocol() -> None:
    """The decision rule of the predictive studies (PRE-GEN-001, sections 5 and 7)."""
    study = load(LAB / "Results/gen/pred-G4-nqopen-j1.json")
    threshold = study["units"]["17"]["smallest_useful_gain"]
    width, height = 744, 272  # drawing units; boxes sit on an 8-unit grid
    fig = plt.figure(figsize=(width / 100, height / 100))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    def box(x, y, w, h, title, *lines, color=SOFT):
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=0.9))
        ax.text(x + 12, y + 20, title, fontsize=8.6, weight="semibold", va="center")
        for i, line in enumerate(lines):
            ax.text(x + 12, y + 40 + 15 * i, line, fontsize=7.4, color=SOFT, va="center")

    def wire(*points, color=SOFT):
        xs, ys = zip(*points, strict=True)
        ax.plot(xs[:-1], ys[:-1], color=color, lw=0.9, solid_capstyle="butt")
        ax.annotate(
            "",
            xy=points[-1],
            xytext=points[-2],
            arrowprops={"arrowstyle": "-|>", "lw": 0.9, "color": color, "shrinkA": 0, "shrinkB": 0},
        )

    box(8, 88, 144, 72, "Model answers", "one row per question", "a judge model labels it")
    box(208, 8, 208, 72, "Baseline", "output-side features only", "Brier score on held-out rows")
    box(
        208,
        168,
        208,
        72,
        "Baseline + internal readout",
        "adds a linear readout of the state",
        "Brier score on held-out rows",
        color=TEAL,
    )
    box(
        480,
        88,
        256,
        72,
        "Gain = Brier(baseline) − Brier(+ readout)",
        "95% cluster-bootstrap interval",
        f"supported only if lower bound > {threshold}",
        color=TEAL,
    )
    wire((152, 112), (180, 112), (180, 44), (208, 44))
    wire((152, 136), (180, 136), (180, 204), (208, 204), color=TEAL)
    wire((416, 44), (448, 44), (448, 112), (480, 112))
    wire((416, 204), (448, 204), (448, 136), (480, 136), color=TEAL)
    box(
        480, 184, 256, 56, "Controls must add nothing", "shuffled labels, random features, metadata"
    )
    wire((608, 184), (608, 160))
    ax.text(
        8,
        260,
        "Readouts and penalties are fitted on development rows. The rule is frozen before the "
        "held-out rows are scored, once.",
        fontsize=7.4,
        color=MUTED,
        va="center",
    )
    save(fig, "fig0-protocol")


def figure_hero() -> None:
    fig = plt.figure(figsize=(7.4, 6.0))
    left, right = (0.165, 0.325), (0.645, 0.325)
    top, bottom = (0.555, 0.31), (0.07, 0.29)

    def panel(column, row):
        return fig.add_axes((column[0], row[0], column[1], row[1]))

    ax = panel(left, top)
    study = load(LAB / "Results/gen/pred-G4-nqopen-j1.json")["units"]["17"]
    table = study["table"]
    rows = [
        ("Output only", table["output"]["brier"], MUTED),
        ("+ question state", table["output_plus_question_state"]["brier"], MUTED),
        ("+ internal readout", table["fused"]["brier"], TEAL),
    ]
    for i, (_, value, color) in enumerate(rows):
        ax.barh(i, value, height=0.5, color=color)
        ax.text(value + 0.004, i, f"{value:.4f}", va="center", fontsize=8)
    rows_axis(ax, range(3), [r[0] for r in rows])
    ax.set_xlim(0, 0.235)
    ax.set_ylim(2.5, -0.5)
    ax.set_xticks([0, 0.1, 0.2], ["0", "0.1", "0.2"])
    ax.set_xlabel("Brier score, lower is better")
    gain = study["primary_contrast_output_minus_fused_brier"]
    head(
        fig,
        0.02,
        0.955,
        "1",
        "Internals predict errors",
        f"Gemma 3 4B, NQ-Open, {study['n_test']:,} held-out rows",
        "gain " + interval_text(gain["estimate"], gain["ci_low"], gain["ci_high"]),
    )

    ax = panel(right, top)
    causal = load(LAB / "Runs/causal1-result.json")
    tau = causal["tau"]
    ax.axvspan(-tau, tau, color=BAND, lw=0, alpha=0.7)
    ax.axvline(0, color=AXIS, lw=0.8)
    names = sorted(causal["targets"], key=lambda k: (int(k[1:]), k[0]))
    for i, key in enumerate(names):
        d = causal["targets"][key]["D"]
        interval(ax, i, d["estimate"], d["lo95"], d["hi95"], TEAL)
    kind = {"a": "answer", "q": "question"}
    rows_axis(ax, range(len(names)), [f"L{k[1:]} {kind[k[0]]}" for k in names])
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlim(-0.04, 0.04)
    ax.set_xticks([-tau, 0, tau], [f"−{tau}", "0", f"+{tau}"])
    ax.set_xlabel("accuracy at +2σ minus −2σ")
    head(
        fig,
        0.52,
        0.955,
        "2",
        "Steering them changes little",
        f"{causal['n_rows']:,} questions per condition, 95% intervals",
        f"grey band: tolerance ±{tau}",
    )

    ax = panel(left, bottom)
    before = load(VAL / "mis4-stage1-exploratory-keyprobe.json")["probe_residual_B"]
    after = load(VAL / "mis5-stage2-analysis.json")
    low, high = before["heldout_accuracy_ci95_cluster_bootstrap"]
    ax.axvline(0.25, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.add_patch(Rectangle((0.20, 0.65), 0.10, 0.7, color=BAND, lw=0))
    ax.plot([low, high], [0, 0], color=AMBER, lw=1.8)  # narrower than the marker
    ax.plot(before["heldout_accuracy"], 0, "o", ms=6, color=AMBER, mec="white", mew=1.0)
    ax.plot(after["gate_accuracy_heldout"], 1, "o", ms=6, color=AMBER, mec="white", mew=1.0)
    ax.text(
        before["heldout_accuracy"],
        -0.3,
        f"{before['heldout_accuracy']:.3f}",
        ha="center",
        fontsize=8,
    )
    ax.text(
        after["gate_accuracy_heldout"],
        0.7,
        f"{after['gate_accuracy_heldout']:.4f}",
        ha="center",
        fontsize=8,
    )
    rows_axis(ax, [0, 1], ["Stage 1 probe", "Refit after\nrank-3 erasure"])
    ax.set_ylim(1.75, -0.6)
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("held-out accuracy reading the key letter")
    note(ax, "gate needed 0.20–0.30", (0.29, 1.28), (0.4, 1.5))
    head(
        fig,
        0.02,
        0.46,
        "3",
        "The readout also knows the key",
        "Gemma 3 4B. Dashed line: chance, 0.25",
        f"stage 1: n = {before['heldout_n']:,}, 95% interval {low:.3f} to {high:.3f}",
    )

    ax = panel(right, bottom)
    rag = load(VAL / "pre-rag-001-analysis-final.json")["results"]
    ax.axvline(0, color=AXIS, lw=0.8)
    for i, key in enumerate("AB"):
        d = rag[key]["decisive_coverage"]
        interval(ax, i, 100 * d["gain"], 100 * d["ci_low"], 100 * d["ci_high"], TEAL)
        ax.text(100 * d["gain"], i - 0.26, f"{100 * d['gain']:+.1f}", ha="center", fontsize=8)
    need = 50 * rag["A"]["decisive_coverage"]["gain"]
    ax.plot([need, need], [0.74, 1.26], color=INK, lw=0.9, ls=(0, (2, 2)))
    note(ax, f"needed {need:.1f}", (need, 1.24), (14, 1.52))
    rows_axis(ax, [0, 1], ["Spanish laws", "Debian\nhandbook"])
    ax.set_ylim(1.75, -0.6)
    ax.set_xlim(-6, 36)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("points of coverage gained")
    head(
        fig,
        0.52,
        0.46,
        "4",
        "Transfer is not established",
        f"RAG at 90% accuracy, n = {rag['A']['n']} and {rag['B']['n']}, 95% intervals",
    )
    save(fig, "fig1-hero")


def figure_erasure() -> None:
    """Both models on one axis: linear up to 3 directions, then logarithmic. LEACE sits apart."""
    curves = {
        "Gemma": (load(VAL / "mis5-key-erasure.json"), TEAL),
        "Qwen": (load(VAL / "mis7-key-erasure.json"), AMBER),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.77, bottom=0.2, wspace=0.24)
    spots = {"Gemma": 900, "Qwen": 1400}  # where LEACE is drawn; not a number of directions
    for ax, field in zip(axes, ("key_accuracy", "gain"), strict=True):
        ax.set_xscale("symlog", linthresh=3, linscale=0.6)
        ax.axvspan(620, 2100, color=BAND, lw=0, alpha=0.6, zorder=0)
        for model, (data, color) in curves.items():
            inlp, control = data["inlp"], data["random_control"]
            x = [p["removed"] for p in inlp]
            ax.plot(x, [p[field] for p in control], color=MUTED, lw=1.3, ls=(0, (4, 1.5)), zorder=2)
            marker = "o" if model == "Gemma" else "D"
            spot = spots[model]
            if field == "gain":
                low, high = [p["ci95"][0] for p in inlp], [p["ci95"][1] for p in inlp]
                ax.fill_between(x, low, high, color=color, alpha=0.15, lw=0)
                ax.plot([spot] * 2, data["leace"]["ci95"], color=color, lw=1.8, zorder=3)
            ax.plot(x, [p[field] for p in inlp], color=color, lw=1.8, zorder=3)
            for p in (inlp[0], inlp[-1]):
                ax.plot(p["removed"], p[field], marker, ms=5.5, color=color, mec="white", zorder=4)
            ax.plot(
                spot,
                data["leace"][field],
                marker,
                ms=5.5,
                mfc="white",
                mec=color,
                mew=1.4,
                zorder=5,
            )
        ax.set_xlim(-0.35, 2100)
        ax.set_xticks([0, 3, 9, 30, 90, 360, 1120], ["0", "3", "9", "30", "90", "360", "LEACE"])
        ax.minorticks_off()
        ax.set_xlabel("directions removed by INLP\n(linear to 3, then logarithmic)")

    (gemma, _), (qwen, _) = curves.values()
    ax = axes[0]
    ax.axhspan(0.20, 0.30, color=BAND, lw=0, zorder=0)
    ax.text(-0.2, 0.215, "gate 0.20–0.30", fontsize=7.2, color=SOFT)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    g, q = gemma["inlp"][-1], qwen["inlp"][1]
    note(ax, "Gemma 3 4B", (g["removed"], g["key_accuracy"]), (28, 0.5), TEAL)
    note(ax, "Qwen3-4B", (q["removed"], q["key_accuracy"]), (0.5, 0.36), AMBER)
    note(ax, "random directions", (6, qwen["random_control"][-1]["key_accuracy"]), (12, 0.66))
    head(
        fig,
        0.02,
        0.925,
        "a",
        "Gemma’s key outlasts INLP, not LEACE",
        "held-out accuracy of a refitted key probe",
        f"n = {gemma['heldout_rows']:,} (Gemma), {qwen['heldout_rows']} (Qwen)",
    )

    ax = axes[1]
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylim(-0.065, 0.16)
    ax.set_yticks([-0.05, 0, 0.05, 0.1, 0.15], ["−0.05", "0", "0.05", "0.10", "0.15"])
    note(ax, "Gemma 3 4B", (g["removed"], g["gain"]), (30, 0.07), TEAL)
    note(ax, "Qwen3-4B", (9, qwen["inlp"][-1]["gain"]), (20, -0.045), AMBER)
    note(ax, "random directions", (15, gemma["random_control"][5]["gain"]), (1, 0.092))
    kept = 100 * gemma["leace"]["gain"] / gemma["inlp"][0]["gain"]
    head(
        fig,
        0.52,
        0.925,
        "b",
        f"{kept:.0f}% of the Gemma gain remains",
        "Brier gain over output features, 95% intervals",
        "exploratory, not preregistered",
    )
    save(fig, "fig2-key-erasure")


def figure_rag() -> None:
    final = load(VAL / "pre-rag-001-analysis-final.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.77, bottom=0.21, wspace=0.12)
    titles = {"A": ("a", "Spanish laws (BOE)", 0.02), "B": ("b", "Debian handbook", 0.535)}
    for ax, key in zip(axes, "AB", strict=True):
        res = final["results"][key]
        ax.axhline(10, color=INK, lw=0.8, ls=(0, (3, 3)))
        base = 100 * (1 - res["accuracy"])
        ax.plot(100, base, "s", ms=6, mfc="white", mec=INK, mew=1.2, clip_on=False, zorder=4)
        for name, color in (("M0", TEAL), ("M1", AMBER)):
            p = final["operating_point"][name][key]
            cx, cy = 100 * p["coverage"], 100 * (1 - p["accuracy"])
            ax.plot(cx, cy, "o", ms=7, color=color, mec="white", mew=1.0, zorder=4)
            field = "base_coverage" if name == "M0" else "new_coverage"
            c90 = 100 * res["decisive_coverage"][field]
            ax.plot(c90, 10, "D", ms=5, mfc="white", mec=color, mew=1.4, zorder=5)
        ax.set_xlim(50, 101)
        ax.set_ylim(0, 30)
        ax.set_xticks([50, 60, 70, 80, 90, 100], [f"{v}%" for v in (50, 60, 70, 80, 90, 100)])
        ax.set_xlabel("coverage: share of answers accepted")
        tag, title, x = titles[key]
        auroc = [res["scores"][m]["auroc"] for m in ("M0", "M1")]
        head(
            fig,
            x,
            0.925,
            tag,
            title,
            f"{res['n']} labelled answers, AUROC {auroc[0]:.3f} → {auroc[1]:.3f} with probe",
            "point estimates: the result file stores no intervals for them",
        )
    axes[0].set_yticks([0, 10, 20, 30], ["0%", "10%", "20%", "30%"])
    axes[0].set_ylabel("risk: wrong among accepted")

    def at(name, key):
        p = final["operating_point"][name][key]
        return 100 * p["coverage"], 100 * (1 - p["accuracy"])

    a, b = axes
    note(a, "black box keeps\nits 90% promise", at("M0", "A"), (53, 3.6), TEAL)
    note(a, "with probe: more accepted,\ntarget missed", at("M1", "A"), (61, 19.5), AMBER)
    note(b, "black box", at("M0", "B"), (58, 3.4), TEAL)
    note(b, "with probe", at("M1", "B"), (77, 15.0), AMBER)
    a.text(50.6, 10.6, "target risk", fontsize=7.2, color=SOFT)

    def key_mark(marker, face, label):
        return Line2D([], [], ls="", marker=marker, ms=5.5, mfc=face, mec=INK, mew=1.1, label=label)

    fig.legend(
        handles=[
            key_mark("o", INK, "threshold fixed in advance"),
            key_mark("D", "white", "best threshold chosen on the test set"),
            key_mark("s", "white", "accept everything"),
        ],
        loc="lower center",
        ncols=3,
        frameon=False,
        fontsize=7.5,
        handletextpad=0.3,
    )
    save(fig, "fig3-rag-operating-points")


def judge_counts() -> dict[str, Counter]:
    """J1 verdicts by blind label on the test and reserve answers of PRE-RAG-001."""
    out = {"correct": Counter(), "incorrect": Counter()}
    text = (VAL / "pre-rag-001-blind-labels.jsonl").read_text(encoding="utf-8")
    for line in text.splitlines():
        row = json.loads(line)
        if row["set"] != "CAL" and row["label"] in out:
            out[row["label"]][row["judge"]] += 1
    return out


def figure_judge() -> None:
    fig = plt.figure(figsize=(7.4, 3.4))
    ax = fig.add_axes((0.11, 0.16, 0.34, 0.57))
    counts = judge_counts()
    for i, (label, color) in enumerate((("correct", TEAL), ("incorrect", AMBER))):
        n = sum(counts[label].values())
        k = counts[label]["correct"]
        ax.barh(i, 100, height=0.46, color=BAND)
        ax.barh(i, 100 * k / n, height=0.46, color=color)
        ax.text(
            0,
            i - 0.36,
            f"accepted {k} of {n} ({100 * k / n:.{0 if k < 0.99 * n else 1}f}%)",
            fontsize=8,
        )
    rows_axis(ax, [0, 1], ["Correct\nanswers", "Wrong\nanswers"])
    ax.set_ylim(1.45, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
    ax.set_xlabel("share the judge accepted")
    head(
        fig,
        0.02,
        0.92,
        "a",
        "The small judge lets errors through",
        "Phi-3.5-mini verdicts against blind automatic labels",
    )

    ax = fig.add_axes((0.65, 0.16, 0.33, 0.57))
    second = load(VAL / "mis7-second-model.json")
    first = load(VAL / "mis4-stage1-analysis.json")
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.axvline(0.01, color=INK, lw=0.8, ls=(0, (2, 2)))
    second_model(ax, first, second)
    ax.set_xlabel("Brier gain of the prompt-time state")
    head(
        fig,
        0.52,
        0.92,
        "b",
        "The gain does not replicate",
        f"held-out n = {first['counts']['eligible_heldout']:,} (Gemma), "
        f"{second['eligible_heldout']} (Qwen), 95% intervals",
    )
    save(fig, "fig4-judge-second-model")


def second_model(ax, first, second) -> None:
    rows = [
        ("Gemma 3 4B", first["H1_gain_M0_minus_M1"], first["H1_ci95"], TEAL),
        ("neutral prompt", first["secondary_gain_M0_minus_M1c"], first["secondary_ci95"], MUTED),
        ("Qwen3-4B", second["gain_M1"], second["gain_M1_ci95"], AMBER),
        ("neutral prompt", second["gain_M1c"], second["gain_M1c_ci95"], MUTED),
    ]
    heights = (0, 0.8, 2.0, 2.8)
    for y, (_, value, (lo, hi), color) in zip(heights, rows, strict=True):
        interval(ax, y, value, lo, hi, color)
        ax.text(hi + 0.005, y, signed(value), va="center", fontsize=7.6)
    rows_axis(ax, heights, [r[0] for r in rows])
    ax.set_ylim(3.3, -0.75)
    ax.set_xlim(-0.04, 0.165)
    ax.set_xticks([0, 0.05, 0.1, 0.15], ["0", "0.05", "0.10", "0.15"])
    note(ax, "threshold 0.01", (0.01, 1.35), (0.04, 1.35))


def figure_ptrue() -> None:
    """What the state adds once P(True) is in the baseline: PRE-REL-002 and PRE-MIS-006."""
    qwen = load(VAL / "pre-rel-002-analysis.json")
    extra = load(VAL / "pre-rel-002-exploratory.json")["baselines"]["output_sampling"]
    gemma = load(VAL / "mis6-line1-scores.json")
    verdict = qwen["contrasts"]["primary"]["brier_gain"]
    beyond, sampling = (gemma["contrasts"][k] for k in ("readout_beyond_ptrue", "H1b"))
    fig = plt.figure(figsize=(7.4, 3.5))
    ax = fig.add_axes((0.165, 0.15, 0.305, 0.56))
    rows = [
        (0.0, "Qwen3-4B", verdict["estimate"], verdict["ci95"], AMBER),
        (0.8, "without P(True)*", extra["gain"], extra["gain_ci95"], AMBER),
        (2.2, "Gemma 3 4B*", beyond["gain"], beyond["ci95"], TEAL),
        (3.0, "without P(True)", sampling["gain"], sampling["ci95"], TEAL),
    ]
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.axvline(0.01, color=INK, lw=0.8, ls=(0, (2, 2)))
    for y, _, value, (low, high), color in rows:
        interval(ax, y, value, low, high, color)
        ax.text(max(high, 0.0105) + 0.0025, y, signed(value), va="center", fontsize=8)
    rows_axis(ax, [r[0] for r in rows], [r[1] for r in rows])
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(-0.003, 0.077)
    ax.set_xticks([0, 0.02, 0.04, 0.06], ["0", "0.02", "0.04", "0.06"])
    ax.set_xlabel("Brier gain of the state")
    note(ax, "threshold 0.01", (0.01, 1.5), (0.022, 1.5))
    head(
        fig,
        0.02,
        0.92,
        "a",
        "Little on Qwen, much on Gemma",
        "baseline: output, sampling, P(True). 95% intervals",
        "* computed after the verdict of its study",
    )

    ax = fig.add_axes((0.675, 0.15, 0.29, 0.56))
    names = ("ptrue", "B", "B+S"), ("P(True)", "M0+BB+P(True)", "M1+BB+P(True)")
    labels = ("P(True) alone", "all signals", "all + state")
    for start, scores, keys, color in (
        (0.0, qwen["scores"], names[0], AMBER),
        (2.8, gemma["scores"], names[1], TEAL),
    ):
        for i, key in enumerate(keys):
            value = scores[key]["auroc"]
            ax.plot([0.5, value], [start + 0.7 * i] * 2, color=BAND, lw=1.6, zorder=2)
            ax.plot(value, start + 0.7 * i, "o", ms=7, color=color, mec="white", zorder=4)
            ax.text(value + 0.018, start + 0.7 * i, f"{value:.3f}", va="center", fontsize=8)
    spots = [start + 0.7 * i for start in (0.0, 2.8) for i in range(3)]
    rows_axis(ax, spots, labels * 2)
    for start, model in ((0.0, "Qwen3-4B"), (2.8, "Gemma 3 4B")):
        ax.text(0.5, start - 0.42, model, fontsize=8, weight="semibold", va="center")
    ax.set_ylim(4.6, -0.75)
    ax.set_xlim(0.5, 1.0)
    ax.set_xticks([0.5, 0.75, 1], ["0.5", "0.75", "1"])
    ax.set_xlabel("AUROC, higher is better")
    head(
        fig,
        0.52,
        0.92,
        "b",
        "P(True) is weaker on Gemma",
        f"TriviaQA, {qwen['counts']['test']['rows']:,} rows, fixed rule (Qwen)",
        f"NQ-Open, {gemma['held_out_rows']:,} rows, judge model (Gemma)",
    )
    save(fig, "fig5-ptrue")


def main() -> None:
    figure_protocol()
    figure_hero()
    figure_rag()
    if (VAL / "mis7-key-erasure.json").exists():
        figure_erasure()
    if (VAL / "mis7-second-model.json").exists():
        figure_judge()
    figure_ptrue()


if __name__ == "__main__":
    main()
