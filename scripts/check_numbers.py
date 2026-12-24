"""Check every number in the README and the final record, or in the files given, against docs/validation/.

    uv run --locked python scripts/check_numbers.py [file ...]

A claim is a phrase whose numbers are formatted here from the stored result files, for example
"0.1260 (0.1178 to 0.1339)". A constant is a phrase about the design, copied from a protocol. Every
numeric token of a document must lie inside one of these phrases. A changed digit therefore leaves a
token uncovered and the check fails, with the line. Standard library only, so it runs in CI.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "docs" / "validation"
LAB = "lab/experiments/"
DOCUMENTS = ("README.md", "docs/research.md")


def load(name: str):
    return json.loads((VAL / name).read_text(encoding="utf-8"))


def ci(estimate: float, low: float, high: float, digits: int = 4, scale: float = 1.0) -> str:
    return "{:.{d}f} ({:.{d}f} to {:.{d}f})".format(
        estimate * scale, low * scale, high * scale, d=digits
    )


def ci_of(d: dict, digits: int = 4, scale: float = 1.0) -> str:
    low = d.get("ci_low", d.get("lo95"))
    high = d.get("ci_high", d.get("hi95"))
    return ci(d.get("estimate", d.get("gain")), low, high, digits, scale)


def claims() -> list[str]:
    """Phrases with numbers, all computed from the result files."""
    out: list[str] = []
    add = out.append

    # Line 1
    held = load(LAB + "Runs/exp017-heldout-nqopen/heldout.json")
    add(ci_of(held["primary_contrast_output_minus_fused_brier"]))
    add(f"{held['n_test']:,} rows")
    gen = load(LAB + "Results/gen/pred-G4-nqopen-j1.json")
    unit = gen["units"]["17"]
    add(ci_of(unit["primary_contrast_output_minus_fused_brier"]))
    add(ci_of(unit["secondary_contrasts"]["output_plus_question_state_minus_fused"]))
    add(f"{100 * gen['share_before_answer']['share']:.0f}% of the gain")
    for name in ("output", "output_plus_question_state", "internal", "fused"):
        row = unit["table"][name]
        add(f"{row['brier']:.4f}")
        add(f"{row['brier']:.4f} | {row['auroc']:.3f}")
    for model, layer in (("X", "16"), ("G1", "13")):
        d = load(LAB + f"Results/gen/pred-{model}-nqopen-j1.json")["units"][layer]
        add(ci_of(d["primary_contrast_output_minus_fused_brier"]))
    six = load("mis6-line1-analysis.json")
    for h in ("h1a", "h1b"):
        add(ci(six[f"{h}_gain"], *six[f"{h}_ci95"]))
    add(f"{six['held_out_rows']:,} held-out")

    # Line 3
    causal = load(LAB + "Runs/causal1-result.json")
    d = [t["D"] for t in causal["targets"].values()]
    changed = [v for t in causal["targets"].values() for v in t["text_change"].values()]
    add(f"between {min(x['lo95'] for x in d):.4f} and {max(x['hi95'] for x in d):.4f}")
    add(f"{100 * min(changed):.0f}% to {100 * max(changed):.0f}% of the answers")
    add(f"{causal['n_rows']:,} questions")
    add(f"±{causal['tau']}")

    # Line 2, Gemma
    one = load("mis4-stage1-analysis.json")
    add(ci(one["H1_gain_M0_minus_M1"], *one["H1_ci95"]))
    add(ci(one["secondary_gain_M0_minus_M1c"], *one["secondary_ci95"]))
    add(f"{one['counts']['eligible_heldout']:,} held-out")
    add(f"AUROC {one['auroc']['M0']:.3f} to {one['auroc']['M1']:.3f}")
    probe = load("mis4-stage1-exploratory-keyprobe.json")["probe_residual_B"]["heldout_accuracy"]
    add(f"{probe:.3f}")
    five = load("mis5-stage2-analysis.json")
    add(f"{five['gate_accuracy_heldout']:.4f}")
    add(ci(five["gain_m1_projected"], *five["gain_m1_projected_ci95"]))

    # Retrieval study
    rag = load("pre-rag-001-analysis-final.json")
    a, b = rag["results"]["A"], rag["results"]["B"]
    for r in (a, b):
        cov = r["decisive_coverage"]
        add(
            f"{100 * cov['gain']:.1f} points ({100 * cov['ci_low']:.1f} to {100 * cov['ci_high']:.1f})"
        )
        add(ci_of(r["m1_vs_m0"]["brier"]))
        add(f"{r['n']} labelled")
        add(f"{r['scores']['M0']['auroc']:.3f} to {r['scores']['M1']['auroc']:.3f}")
    add(f"at least {50 * a['decisive_coverage']['gain']:.1f} points")
    for key in "AB":
        for name in ("M0", "M1"):
            p = rag["operating_point"][name][key]
            add(f"{100 * p['coverage']:.1f}% | {100 * p['accuracy']:.1f}%")
            add(f"accepted {100 * p['coverage']:.1f}% at {100 * p['accuracy']:.1f}% accuracy")
    v4 = rag["gates"]["V4_judge"]["value"]
    add(f"agreement {v4['agreement']:.3f}, kappa {v4['cohen_kappa']:.3f}")
    rows = [
        json.loads(line)
        for line in (VAL / "pre-rag-001-blind-labels.jsonl").read_text("utf-8").splitlines()
    ]
    judge = Counter((r["label"], r["judge"]) for r in rows if r["set"] != "CAL")
    good = sum(v for (label, _), v in judge.items() if label == "correct")
    bad = sum(v for (label, _), v in judge.items() if label == "incorrect")
    passed = judge["incorrect", "correct"]
    add(f"{judge['correct', 'correct']} of {good} correct")
    add(f"{passed} of {bad} wrong answers ({100 * passed / bad:.0f}%)")
    add(f"rejected {judge['correct', 'incorrect']} correct")
    s = rag["judge_label_sensitivity"]["A"]["coverage"]
    add(f"{100 * s['gain']:.1f} points ({100 * s['ci_low']:.1f} to {100 * s['ci_high']:.1f})")

    # Second model and erasure
    qwen = load("mis7-second-model.json")
    add(f"{qwen['eligible_heldout']} held-out")
    add(f"{qwen['eligible_rows']} eligible")
    add(f"{qwen['run']['items_complete']:,} questions")
    if "gain_M1" in qwen:
        for name in ("M1", "M1c"):
            add(ci(qwen[f"gain_{name}"], *qwen[f"gain_{name}_ci95"]))
        add(f"AUROC {qwen['scores']['M0']['auroc']:.3f} to {qwen['scores']['M1']['auroc']:.3f}")
        add(f"{qwen['exploratory_key_probe']['heldout_accuracy']:.3f}")
    multiple = load("multiplicity.json")
    add(f"{multiple['contrasts_in_family']} confirmatory contrasts")
    rival = load("mis7-lookup-rival.json")["rivals"]["neutral_and_chosen_letter"]
    right = round(rival["accuracy"] * rival["n_held"])
    add(f"{right} of {rival['n_held']} held-out")
    curve = load("mis7-key-erasure.json")
    for p in (*curve["inlp"], curve["leace"], curve["random_control"][-1]):
        add(f"{p['key_accuracy']:.3f}")
        add(ci(p["gain"], *p["ci95"]))
        if "removed" in p:
            add(f"{p['removed']} | {p['key_accuracy']:.3f} | {ci(p['gain'], *p['ci95'])}")
    last = curve["inlp"][-1]
    add(f"{last['removed']} directions")
    gemma = load("mis5-key-erasure.json")
    for p in (gemma["inlp"][0], gemma["inlp"][-1], gemma["leace"], gemma["random_control"][-1]):
        add(f"{p['key_accuracy']:.3f}")
        add(ci(p["gain"], *p["ci95"]))
        if "removed" in p:
            add(f"{p['removed']} | {p['key_accuracy']:.3f} | {ci(p['gain'], *p['ci95'])}")
    add(f"{gemma['inlp'][-1]['removed']} directions")
    add(f"{gemma['inlp'][-1]['step']} rounds")
    add(f"{gemma['development_rows']:,} development")
    add(f"{gemma['heldout_rows']:,} held-out")
    add(f"{100 * gemma['leace']['gain'] / gemma['inlp'][0]['gain']:.0f}% of the gain")
    counts = one["reporting"]
    add(f"{counts['eligible_total'] - counts['eligible_heldout_B_prime']:,} development")
    add(f"{curve['development_rows']} development")
    add(f"AUROC {qwen['scores']['M0']['auroc']:.3f}, against {one['auroc']['M0']:.3f}")
    c = qwen["counts"]
    add(f"{c['A']['correct']:,} of {qwen['run']['items_complete']:,}")
    share = 100 * qwen["incorrect_heldout"] / qwen["eligible_heldout"]
    add(f"{share:.0f}% of the held-out")

    # P(True) on Gemma, and the hand labels of the retrieval study
    gemma = load("mis6-line1-scores.json")
    beyond = gemma["contrasts"]["readout_beyond_ptrue"]
    add(ci(beyond["gain"], *beyond["ci95"]))
    base, full, alone = (gemma["scores"][k] for k in ("M0+BB+P(True)", "M1+BB+P(True)", "P(True)"))
    add(f"AUROC goes from {base['auroc']:.3f} to {full['auroc']:.3f}")
    add(f"covers {100 * full['coverage_at_90']:.1f}% of the answers")
    for row in gemma["scores"].values():
        add(f"{row['brier']:.4f} | {row['auroc']:.3f} | {row['ece']:.4f}")
    qwen_alone = load("pre-rel-002-analysis.json")["scores"]["ptrue"]["auroc"]
    add(f"(AUROC {qwen_alone:.3f}) and poorly on Gemma (AUROC {alone['auroc']:.3f})")
    add(f"AUROC of {qwen_alone:.3f} here and {alone['auroc']:.3f} on")
    audit = load("pre-rag-001-human-audit.json")["all"]
    same = audit["automatic_three_classes"]
    add(f"{same['agree']} of {same['rows']} rows (kappa {same['kappa']:.3f})")
    add(f"{same['agree']} of {same['rows']} agree, kappa {same['kappa']:.3f}")
    decided = audit["automatic_decided"]
    add(f"{decided['agree']} of {decided['rows']} rows that both")
    accepted, good = audit["judge_accepted_correct"]
    add(f"all {good} correct" if accepted == good else f"{accepted} of {good} correct")
    phi = audit["judge_decided"]
    add(f"{phi['agree']} of {phi['rows']} rows (kappa {phi['kappa']:.3f})")
    accepted, bad = audit["judge_accepted_wrong"]
    add(f"{accepted} of {bad} wrong answers ({100 * accepted / bad:.0f}%)")

    # Follow-up study with P(True)
    rel = load("pre-rel-002-analysis.json")
    for contrast in rel["contrasts"].values():
        gain = contrast["brier_gain"]
        add(ci(gain["estimate"], *gain["ci95"]))
    before = rel["share_before_answer"]
    low, high = (100 * v for v in before["ci95"])
    add(f"{100 * before['estimate']:.0f}% ({low:.0f}% to {high:.0f}%) of that")
    for row in rel["scores"].values():
        add(f"{row['brier']:.4f}")
        if row["auroc"]:
            add(f"{row['brier']:.4f} | {row['auroc']:.3f}")
    for name in ("B", "B+S"):
        p = rel["scores"][name]["fixed_threshold"]["0.90"]
        add(f"{100 * p['coverage']:.1f}% at {100 * p['accuracy']:.1f}% accuracy")
    cover = rel["contrasts"]["primary"]["coverage_gain_fixed_threshold"]["0.90"]
    low, high = (100 * v for v in cover["ci95"])
    add(f"{100 * cover['estimate']:.1f} points ({low:.1f} to {high:.1f})")
    total = sum(c["rows"] for c in rel["counts"].values())
    add(f"{total:,} questions")
    add(f"{100 * rel['truncated'] / total:.2f}% of the answers")
    add(f"{rel['counts']['test']['rows']:,} test")
    for row in load("pre-rel-002-exploratory.json")["baselines"].values():
        add(ci(row["gain"], *row["gain_ci95"]))
    return out


PRE = "docs/preregistration/"
# Design facts: (phrase, file that fixes it, words that the file must still contain).
CONSTANTS: list[tuple[str, str, str]] = [
    ("95% cluster-bootstrap intervals", PRE + "PRE-RAG-001.md", "95%"),
    ("95% percentile interval", PRE + "PRE-RAG-001.md", "95%"),
    ("95% interval", PRE + "PRE-CAUSAL-001.md", "the 95% interval of D"),
    ("95% intervals", PRE + "PRE-CAUSAL-001.md", "the 95% interval of D"),
    ("interest is 0.01", PRE + "PRE-GEN-001.md", "0.01 of Brier"),
    ("at least 0.01", PRE + "PRE-REL-002.md", "estimate of at least 0.01"),
    ("threshold of 0.01", PRE + "PRE-REL-002.md", "estimate of at least 0.01"),
    ("the 0.01 that we had set", PRE + "PRE-REL-002.md", "estimate of at least 0.01"),
    ("bound is below 0.01", PRE + "PRE-REL-002.md", "Upper bound below 0.01"),
    ("bound above 0.01", PRE + "PRE-REL-002.md", "a lower bound above 0.01"),
    ("agreement 0.975, kappa 0.946", PRE + "PRE-REL-002.md", "Agreement 0.975, kappa 0.946"),
    ("97.5% of 119 answers", PRE + "PRE-REL-002.md", "Agreement 0.975, kappa 0.946, 119"),
    ("120 pilot answers", PRE + "PRE-REL-002.md", "labels the 120 answers"),
    ("90% target", PRE + "PRE-REL-002.md", "target accuracies of 50%, 70% and 90%"),
    ("for 90% accuracy", PRE + "PRE-REL-002.md", "target accuracies of 50%, 70% and 90%"),
    ("100 answers by hand", "docs/validation/pre-rag-001-human-audit.md", "labelled 100 answers"),
    ("50 for each corpus", "docs/validation/pre-rag-001-human-audit.md", "first 50 rows"),
    ("checked 100 of them", "docs/validation/pre-rag-001-human-audit.md", "100 of the 680"),
    ("labelled 100 of the answers", "docs/validation/pre-rag-001-human-audit.md", "100 of the 680"),
    ("98 of 100", "docs/validation/pre-rag-001-human-audit.md", "98 of 100 rows"),
    ("clears 0.01", PRE + "PRE-MIS-007-SECOND-MODEL.md", "more than 0.01"),
    ("layer 17", PRE + "PRE-GEN-001.md", "layer 17"),
    ("layer-17", PRE + "PRE-GEN-001.md", "layer 17"),
    ("layer 18 of 36", PRE + "PRE-MIS-007-SECOND-MODEL.md", "18 of 36"),
    ("layer-18", PRE + "PRE-MIS-007-SECOND-MODEL.md", "18 of 36"),
    ("layers 13, 17 and 21", PRE + "PRE-CAUSAL-001.md", "{13, 17, 21}"),
    ("±2σ", PRE + "PRE-CAUSAL-001.md", "+2 sigma"),
    ("against 0.25 by chance", "src/biprism/mis7_second_model.py", '"chance": 0.25'),
    ("chance is 0.25", "src/biprism/mis7_second_model.py", '"chance": 0.25'),
    ("between 0.20 and 0.30", PRE + "PRE-MIS-005-STAGE2-2026-12-22.md", "0.20"),
    ("10 points in coverage", PRE + "PRE-RAG-001.md", "10 points in corpus A"),
    ("at 90% accuracy", PRE + "PRE-RAG-001.md", "accuracy of at least 90%"),
    ("the 90% target", PRE + "PRE-RAG-001.md", "accuracy of at least 90%"),
    ("goes below 0.30", PRE + "PRE-MIS-007-SECOND-MODEL.md", "0.30 or less"),
    ("at most 3 ", "src/biprism/key_erasure.py", "at most three directions"),
    ("about 40 rows", "docs/validation/label-provenance.md", "about 40 rows"),
    ("150 answers", "docs/validation/label-provenance.md", "150 of 150 agree"),
    ("one set of 40 labels", "docs/validation/label-provenance.md", "40 labels"),
    ("4B parameters", PRE + "PRE-GEN-001.md", "Gemma 3 4B"),
]


def constant_phrases() -> list[str]:
    return [phrase for phrase, _, _ in CONSTANTS]


def canonical(text: str) -> str:
    """One spelling for LaTeX and Markdown, with code, links, ids and model names blanked."""
    keep_lines = lambda m: "\n" * m.group(0).count("\n") + " "  # noqa: E731
    for pattern in (
        r"(?s)```.*?```",
        r"(?s)\\begin\{(?:verbatim|lstlisting)\}.*?\\end\{(?:verbatim|lstlisting)\}",
        r"(?s)\A.*?\\begin\{document\}",
        r"(?m)(?<!\\)%.*$",
        r"`[^`\n]*`",
        r"\\(?:texttt|url|path|label|ref|autoref|cite[pt]?|bibliography\w*|includegraphics|input)"
        r"(?:\[[^\]]*\])?\{[^}]*\}",
        r"\\href\{[^}]*\}",
        r"\\begin\{(?:tabular|figure|table)\w*\*?\}(?:\[[^\]]*\])?(?:\{[^\n]*\})?",
        r"\\(?:vspace|hspace|setlength|addtolength)\*?\{[^\n]*",
        r"\]\([^)\n]*\)",
        r"(?s)<[^>]*>",
        r"https?://\S+",
    ):
        flags = 0
        if pattern.startswith("(?m)") and "\\documentclass" not in text and "\\section" not in text:
            continue  # the comment rule is for LaTeX only
        text = re.sub(pattern, keep_lines, text, flags=flags)
    for old, new in (
        ("\\%", "%"),
        ("{,}", ","),
        ("\\,", ""),
        ("~", " "),
        ("\\pm", "±"),
        ("\\sigma", "σ"),
        ("\\times", "×"),
        ("$", ""),
        ("**", ""),
        ("−", "-"),
        ("–", "-"),
        ("--", "-"),
        ("&", "|"),
        ("\\textbf{", ""),
        ("\\emph{", ""),
        ("{", ""),
        ("}", ""),
    ):
        text = text.replace(old, new)
    text = re.sub(r"\b(?:PRE-[A-Z]+|ADR|EXP)-\d+\w?", "ID", text)
    text = re.sub(
        r"Gemma 3 [14]B(?: IT)?|Gemma 3|Qwen3-4B|Qwen3|Phi-3\.5-mini|Phi-3\.5|Phi-3", "MODEL", text
    )
    text = re.sub(r"\bH\d[a-z]?\b|\bM[01]c?\b|\bJ[01]\b|\bL2\b", "NAME", text)
    text = re.sub(r"SHA-256|Apache 2\.0|CC BY-SA 3\.0", "NAME", text)
    text = re.sub(r"(?m)^#+ \d+\. ", "", text)  # section numbers
    text = re.sub(r"\b20\d\d-\d\d-\d\d\b", "DATE", text)
    text = re.sub(r"\bLines? [1-3](?: and [1-3])?\b", "LINE", text)
    text = re.sub(r"\bpanel \d|(?<=[.a-z}] )[1-4]\.(?= [A-Z])", "PANEL", text)  # figure panels
    return re.sub(r"[ \t]+", " ", text)


NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?|(?<=[±<>=~(])\d[\d,]*(?:\.\d+)?")


def uncovered(text: str, phrases: list[str]) -> list[tuple[int, str, str]]:
    """Numeric tokens that no phrase covers: (line, token, context). Phrases may wrap a line."""
    flat = canonical(text)
    covered = [False] * len(flat)
    for phrase in phrases:
        body = r"\s+".join(re.escape(part) for part in phrase.split())
        for m in re.finditer(rf"(?<![\d.]){body}(?![\d]|[.,]\d)", flat):
            covered[m.start() : m.end()] = [True] * (m.end() - m.start())
    out = []
    for m in NUMBER.finditer(flat):
        if not all(covered[i] for i in range(m.start(), m.end()) if flat[i].isdigit()):
            context = " ".join(flat[max(0, m.start() - 45) : m.end() + 35].split())
            out.append((flat.count("\n", 0, m.start()) + 1, m.group(0), context))
    return out


def stale_constants() -> list[str]:
    out = []
    for phrase, source, words in CONSTANTS:
        if words not in (ROOT / source).read_text(encoding="utf-8"):
            out.append(f"{phrase!r}: {source} no longer says {words!r}")
    return out


def main() -> int:
    phrases = claims() + constant_phrases()
    problems = stale_constants()
    for name in sys.argv[1:] or DOCUMENTS:
        text = (ROOT / name).read_text(encoding="utf-8")
        total = len(NUMBER.findall(canonical(text)))
        bad = uncovered(text, phrases)
        print(f"{name}: {total - len(bad)} of {total} numbers traced")
        problems += [f"{name}:{line}: {token!r} in ...{context}..." for line, token, context in bad]
    print("\n".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
