# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8", "numpy>=2,<3"]
# ///
"""Rebuild the four summary figures from the result files in docs/validation/.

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

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "docs" / "validation"
LAB = VAL / "lab" / "experiments"
OUT = ROOT / "docs" / "figures"

TEAL, AMBER = "#007fa3", "#c2710c"
INK, SOFT, RULE = "#1d2429", "#5d676e", "#d9dee1"
GRAY = "#98a2a8"

plt.rcParams.update(
    {
        "font.family": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "text.color": INK,
        "axes.edgecolor": RULE,
        "axes.labelcolor": SOFT,
        "axes.labelsize": 8,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "svg.fonttype": "path",
        "svg.hashsalt": "biprism",
        "pdf.fonttype": 3,
        "savefig.dpi": 300,
    }
)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def head(ax, tag: str, title: str, note: str, y: float = 1.12) -> None:
    """Panel heading: the finding first, then one line that says what is measured."""
    ax.text(0, y + 0.115, f"{tag}  {title}", transform=ax.transAxes, fontsize=10, weight="semibold")
    ax.text(0, y, note, transform=ax.transAxes, fontsize=7.8, color=SOFT)


def note(ax, text: str, xy, xytext, color: str = SOFT, ha: str = "left", **kw) -> None:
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
    ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=3)
    ax.plot(est, y, "o", ms=6.5, color=color, mec="white", mew=1.2, zorder=4)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def figure_hero() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.9))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.88, bottom=0.08, wspace=0.36, hspace=0.78)

    ax = axes[0, 0]
    unit = load(LAB / "Results/gen/pred-G4-nqopen-j1.json")["units"]["17"]["table"]
    rows = [
        ("Output only", unit["output"]["brier"], GRAY),
        ("+ question state", unit["output_plus_question_state"]["brier"], GRAY),
        ("+ internal readout", unit["fused"]["brier"], TEAL),
    ]
    for i, (_, value, color) in enumerate(rows):
        ax.barh(i, value, height=0.52, color=color)
        ax.text(value + 0.004, i, f"{value:.4f}", va="center", fontsize=8)
    ax.set_yticks(range(3), [r[0] for r in rows])
    ax.set_xlim(0, 0.235)
    ax.set_ylim(2.5, -0.5)
    ax.set_xticks([0, 0.1, 0.2])
    ax.spines["left"].set_visible(False)
    head(ax, "1", "Internals predict errors", "Brier score, lower is better. Gemma 3 4B, NQ-Open")

    ax = axes[0, 1]
    causal = load(LAB / "Runs/causal1-result.json")
    tau = causal["tau"]
    ax.axvspan(-tau, tau, color=TEAL, alpha=0.08, lw=0)
    ax.axvline(0, color=RULE, lw=0.8)
    names = sorted(causal["targets"], key=lambda k: (int(k[1:]), k[0]))
    for i, key in enumerate(names):
        d = causal["targets"][key]["D"]
        interval(ax, i, d["estimate"], d["lo95"], d["hi95"], TEAL)
    kind = {"a": "answer", "q": "question"}
    ax.set_yticks(range(len(names)), [f"L{k[1:]} {kind[k[0]]}" for k in names])
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlim(-0.04, 0.04)
    ax.set_xticks([-0.03, 0, 0.03], ["−0.03", "0", "+0.03"])
    ax.spines["left"].set_visible(False)
    head(
        ax, "2", "Steering them changes little", "Accuracy at +2σ minus −2σ. Band: tolerance ±0.03"
    )

    ax = axes[1, 0]
    before = load(VAL / "mis4-stage1-exploratory-keyprobe.json")["probe_residual_B"]
    after = load(VAL / "mis5-stage2-analysis.json")
    ax.axvspan(0.20, 0.30, color=AMBER, alpha=0.16, lw=0)
    for i, value in enumerate((before["heldout_accuracy"], after["gate_accuracy_heldout"])):
        ax.plot([0.25, value], [i, i], color=AMBER, lw=2, zorder=2)
        ax.plot(value, i, "o", ms=8, color=AMBER, mec="white", mew=1.2, zorder=3)
        ax.text(
            value - 0.03, i - 0.26, f"{value:.4f}" if i else f"{value:.3f}", ha="right", fontsize=8
        )
    ax.set_yticks([0, 1], ["Stage 1 probe", "Refit after\nrank-3 erasure"])
    ax.set_ylim(1.75, -0.6)
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.spines["left"].set_visible(False)
    note(ax, "gate needed 0.20–0.30", (0.29, 1.45), (0.42, 1.45), AMBER)
    head(
        ax,
        "3",
        "The readout also knows the key",
        "Held-out accuracy reading the key letter (chance 0.25)",
    )

    ax = axes[1, 1]
    rag = load(VAL / "pre-rag-001-analysis-final.json")["results"]
    ax.axvline(0, color=RULE, lw=0.8)
    for i, (key, color) in enumerate((("A", TEAL), ("B", AMBER))):
        d = rag[key]["decisive_coverage"]
        interval(ax, i, 100 * d["gain"], 100 * d["ci_low"], 100 * d["ci_high"], color)
        ax.text(100 * d["gain"], i - 0.24, f"{100 * d['gain']:+.1f}", ha="center", fontsize=8)
    need = 50 * rag["A"]["decisive_coverage"]["gain"]
    ax.plot([need, need], [0.72, 1.28], color=INK, lw=0.9, ls=(0, (2, 2)))
    note(ax, f"needed {need:.1f}", (need, 1.26), (15, 1.5), INK)
    ax.set_yticks([0, 1], ["Spanish laws", "Debian\nhandbook"])
    ax.set_ylim(1.75, -0.6)
    ax.set_xlim(-6, 36)
    ax.set_xticks([0, 10, 20, 30])
    ax.spines["left"].set_visible(False)
    head(ax, "4", "Transfer is not established", "Points of coverage gained at 90% accuracy, RAG")
    save(fig, "fig1-hero")


def figure_erasure() -> None:
    """Both models on one axis: linear up to 3 directions, then logarithmic. LEACE sits apart."""
    curves = {
        "Gemma": (load(VAL / "mis5-key-erasure.json"), TEAL),
        "Qwen": (load(VAL / "mis7-key-erasure.json"), AMBER),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.7))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.78, bottom=0.13, wspace=0.24)
    spot = 1100  # where LEACE is drawn; it is not a number of directions
    for ax, field in zip(axes, ("key_accuracy", "gain"), strict=True):
        ax.set_xscale("symlog", linthresh=3, linscale=0.6)
        ax.axvspan(620, 2000, color="#f3f5f6", lw=0, zorder=0)
        for data, color in curves.values():
            inlp, control = data["inlp"], data["random_control"]
            x = [p["removed"] for p in inlp]
            ax.plot(x, [p[field] for p in control], color=GRAY, lw=1.5, zorder=2)
            if field == "gain":
                low, high = [p["ci95"][0] for p in inlp], [p["ci95"][1] for p in inlp]
                ax.fill_between(x, low, high, color=color, alpha=0.13, lw=0)
                ax.plot([spot] * 2, data["leace"]["ci95"], color=color, lw=2, zorder=3)
            ax.plot(x, [p[field] for p in inlp], color=color, lw=2, zorder=3)
            for p in (inlp[0], inlp[-1]):
                ax.plot(p["removed"], p[field], "o", ms=6.5, color=color, mec="white", zorder=4)
            ax.plot(
                spot, data["leace"][field], "s", ms=6.5, mfc="white", mec=color, mew=1.6, zorder=5
            )
        ax.set_xlim(-0.35, 2000)
        ax.set_xticks([0, 3, 9, 30, 90, 360, spot], ["0", "3", "9", "30", "90", "360", "LEACE"])
        ax.minorticks_off()
        ax.set_xlabel("directions removed by INLP (log scale)")

    (gemma, _), (qwen, _) = curves.values()
    ax = axes[0]
    ax.axhspan(0.20, 0.30, color=GRAY, alpha=0.18, lw=0)
    ax.text(-0.2, 0.215, "gate 0.20–0.30", fontsize=7.2, color=SOFT)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    g, q = gemma["inlp"][-1], qwen["inlp"][1]
    note(ax, "Gemma 3 4B", (g["removed"], g["key_accuracy"]), (28, 0.5), TEAL)
    note(ax, "Qwen3-4B", (q["removed"], q["key_accuracy"]), (0.5, 0.36), AMBER)
    note(ax, "random directions", (6, qwen["random_control"][-1]["key_accuracy"]), (12, 0.66), GRAY)
    head(
        ax, "a", "INLP struggles, LEACE does not", "Held-out accuracy of a refitted key probe", 1.07
    )

    ax = axes[1]
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylim(-0.065, 0.16)
    ax.set_yticks([-0.05, 0, 0.05, 0.1, 0.15], ["−0.05", "0", "0.05", "0.10", "0.15"])
    note(ax, "Gemma 3 4B", (g["removed"], g["gain"]), (30, 0.07), TEAL)
    note(ax, "Qwen3-4B", (9, qwen["inlp"][-1]["gain"]), (20, -0.045), AMBER)
    title = "Most of the Gemma gain remains"
    head(ax, "b", title, "Brier gain over output features, 95% interval", 1.07)
    save(fig, "fig2-key-erasure")


def figure_rag() -> None:
    final = load(VAL / "pre-rag-001-analysis-final.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.77, bottom=0.13, wspace=0.12)
    titles = {"A": ("a", "Spanish laws (BOE)"), "B": ("b", "Debian handbook")}
    for ax, key in zip(axes, "AB", strict=True):
        res = final["results"][key]
        ax.axhline(10, color=INK, lw=0.8, ls=(0, (3, 3)))
        base = 100 * (1 - res["accuracy"])
        ax.plot(100, base, "o", ms=7, mfc="white", mec=INK, mew=1.3, clip_on=False, zorder=4)
        for name, color in (("M0", TEAL), ("M1", AMBER)):
            p = final["operating_point"][name][key]
            cx, cy = 100 * p["coverage"], 100 * (1 - p["accuracy"])
            ax.plot(cx, cy, "o", ms=8, color=color, mec="white", mew=1.2, zorder=4)
            field = "base_coverage" if name == "M0" else "new_coverage"
            c90 = 100 * res["decisive_coverage"][field]
            ax.plot(c90, 10, "D", ms=5.5, mfc="white", mec=color, mew=1.5, zorder=5)
        ax.set_xlim(50, 101)
        ax.set_ylim(0, 30)
        ax.set_xticks([50, 60, 70, 80, 90, 100], [f"{v}%" for v in (50, 60, 70, 80, 90, 100)])
        ax.set_xlabel("coverage: share of answers accepted")
        tag, title = titles[key]
        head(
            ax,
            tag,
            title,
            f"{res['n']} labelled answers, AUROC {res['scores']['M0']['auroc']:.3f} → "
            f"{res['scores']['M1']['auroc']:.3f} with the probe",
            1.07,
        )
    axes[0].set_yticks([0, 10, 20, 30], ["0%", "10%", "20%", "30%"])
    axes[0].set_ylabel("risk: wrong among accepted")
    op = final["operating_point"]

    def at(name, key):
        p = op[name][key]
        return 100 * p["coverage"], 100 * (1 - p["accuracy"])

    a, b = axes
    note(a, "black box keeps\nits 90% promise", at("M0", "A"), (53, 3.6), TEAL)
    note(a, "with probe: more accepted,\ntarget missed", at("M1", "A"), (61, 19.5), AMBER)
    note(
        a,
        "accept everything",
        (100, 100 * (1 - final["results"]["A"]["accuracy"])),
        (77, 27.2),
        INK,
    )
    cov = 100 * final["results"]["A"]["decisive_coverage"]["new_coverage"]
    note(a, "◇ best cut chosen\non the test set", (cov, 10), (77, 5.0), AMBER)
    note(b, "black box", at("M0", "B"), (58, 3.4), TEAL)
    note(b, "with probe", at("M1", "B"), (77, 15.0), AMBER)
    a.text(50.6, 10.6, "target risk", fontsize=7.2, color=SOFT)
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
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1, 1.12]})
    fig.subplots_adjust(left=0.115, right=0.97, top=0.73, bottom=0.15, wspace=0.42)
    ax = axes[0]
    counts = judge_counts()
    for i, (label, color) in enumerate((("correct", TEAL), ("incorrect", AMBER))):
        n = sum(counts[label].values())
        k = counts[label]["correct"]
        ax.barh(i, 100, height=0.46, color="#eef1f2")
        ax.barh(i, 100 * k / n, height=0.46, color=color)
        ax.text(
            0,
            i - 0.36,
            f"accepted {k} of {n} ({100 * k / n:.{0 if k < 0.99 * n else 1}f}%)",
            fontsize=8,
        )
    ax.set_yticks([0, 1], ["Correct\nanswers", "Wrong\nanswers"])
    ax.set_ylim(1.45, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
    ax.spines["left"].set_visible(False)
    head(
        ax,
        "a",
        "The small judge only errs one way",
        "Phi-3.5-mini verdicts against blind automatic labels",
        1.1,
    )

    ax = axes[1]
    second = load(VAL / "mis7-second-model.json")
    first = load(VAL / "mis4-stage1-analysis.json")
    ax.axvline(0, color=RULE, lw=0.8)
    ax.axvline(0.01, color=INK, lw=0.8, ls=(0, (2, 2)))
    second_model(ax, first, second)
    head(
        ax,
        "b",
        "The gain does not replicate",
        "Brier gain of the prompt-time state, 95% interval",
        1.1,
    )
    save(fig, "fig4-judge-second-model")


def second_model(ax, first, second) -> None:
    rows = [
        ("Gemma 3 4B", first["H1_gain_M0_minus_M1"], first["H1_ci95"], TEAL),
        ("neutral prompt", first["secondary_gain_M0_minus_M1c"], first["secondary_ci95"], GRAY),
        ("Qwen3-4B", second["gain_M1"], second["gain_M1_ci95"], AMBER),
        ("neutral prompt", second["gain_M1c"], second["gain_M1c_ci95"], GRAY),
    ]
    heights = (0, 0.8, 2.0, 2.8)
    for y, (_, value, (lo, hi), color) in zip(heights, rows, strict=True):
        interval(ax, y, value, lo, hi, color)
        label = f"{value:.4f}".replace("-", "−")
        ax.text(hi + 0.005, y, label, va="center", fontsize=7.6)
    ax.set_yticks(heights, [r[0] for r in rows])
    ax.set_ylim(3.3, -0.75)
    ax.set_xlim(-0.04, 0.165)
    ax.set_xticks([0, 0.05, 0.1, 0.15])
    note(ax, "threshold 0.01", (0.01, 1.35), (0.04, 1.35), INK)
    ax.spines["left"].set_visible(False)


def main() -> None:
    figure_hero()
    figure_rag()
    if (VAL / "mis7-key-erasure.json").exists():
        figure_erasure()
    if (VAL / "mis7-second-model.json").exists():
        figure_judge()


if __name__ == "__main__":
    main()
