"""PRE-GEN-001 causal tier (G-C, G-L, G-M, G-N): loading conditions and the blind audit. CPU only.

A ``generate`` run directory holds one ``answers_{condition}.jsonl`` per condition (the same-model
verdict J0 is in each record) and, after ``rejudge``, ``answers_{condition}.j1.jsonl`` with the
cross-model verdicts; ``unrelated_{condition}.jsonl`` holds the answers to the unrelated prompts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from biprism import causal_study as cs
from biprism import gen_study as gs


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _condition_files(run: Path) -> list[tuple[str, Path]]:
    found = []
    for path in sorted(run.glob("answers_*.jsonl")):
        if path.name.endswith(".j1.jsonl"):
            continue
        name = path.stem[len("answers_") :]
        if name != "plain_check":
            found.append((name, path))
    return found


def load_conditions(
    run_dirs: list[str], label: str = "j0", noop_run: str | None = None
) -> tuple[dict, list[str], dict]:
    """Answers and verdicts per condition. ``label`` picks J0 (inline) or J1 (``.j1.jsonl``).
    ``noop_run`` supplies only the no-op of another run (the PRE-CAUSAL-001 run for G4)."""
    if label not in ("j0", "j1"):
        raise gs.GenStudyError(f"unknown label {label!r}")
    conds: dict[str, dict] = {}
    kl: dict[str, dict] = {}
    ids: list[str] | None = None
    sources = [(Path(r), None) for r in run_dirs]
    if noop_run:
        sources.append((Path(noop_run), {"noop"}))
    for run, only in sources:
        sample = json.loads((run / "sample.json").read_text(encoding="utf-8"))
        for name, path in _condition_files(run):
            if only is not None and name not in only:
                continue
            recs = _lines(path)
            row_ids = [r["row_id"] for r in recs]
            ids = ids or row_ids
            if row_ids != ids or sample["row_ids"] != ids:
                raise gs.GenStudyError(f"{run.name}/{name}: rows differ from the other conditions")
            if name in conds:
                raise gs.GenStudyError(f"condition {name} appears in two runs")
            if label == "j0":
                verdicts = [r["verdict"] for r in recs]
            else:
                j1_path = path.with_name(path.stem + ".j1.jsonl")
                if not j1_path.exists():
                    raise gs.GenStudyError(f"{j1_path.name} is missing (run rejudge first)")
                j1 = _lines(j1_path)
                if [r["row_id"] for r in j1] != ids:
                    raise gs.GenStudyError(f"{j1_path.name}: rows differ from the answers")
                verdicts = [r["verdict"] for r in j1]
            conds[name] = {
                "verdicts": verdicts,
                "answers": [r["answer"] for r in recs],
                "unrelated": [r["answer"] for r in _lines(run / f"unrelated_{name}.jsonl")]
                if (run / f"unrelated_{name}.jsonl").exists()
                else [],
            }
            kl_path = run / f"kl_{name}.json"
            if kl_path.exists():
                kl[name] = json.loads(kl_path.read_text(encoding="utf-8"))
    if ids is None:
        raise gs.GenStudyError("no conditions found")
    return conds, ids, kl


def audit_pairs(conds: dict, ids: list[str], target_names: list[str]) -> list[tuple[str, str]]:
    missing = [n for n in target_names if n not in conds]
    if missing:
        raise gs.GenStudyError(f"target conditions missing: {missing}")
    return [(rid, n) for n in target_names for rid in ids]


def build_audit(
    cfg: dict,
    rows: dict,
    model: str,
    claims: list[str],
    run_groups: list[tuple[str, list[str], str | None]],
    prefix: str,
) -> tuple[list[dict], dict]:
    """Blind file and key of steered or ablated answers pooled over the given claims.

    ``run_groups`` holds ``(claim, run_dirs, noop_run)``; the 40 (row, condition) pairs are drawn
    uniformly with the audit seed. The key keeps both verdicts."""
    pairs: list[tuple[str, str, str]] = []
    store: dict[str, tuple[dict, list[str]]] = {}
    for claim, run_dirs, noop_run in run_groups:
        j0, ids, _ = load_conditions(run_dirs, "j0", noop_run)
        try:
            j1, _, _ = load_conditions(run_dirs, "j1", noop_run)
        except gs.GenStudyError:
            j1 = None
        names = [c["name"] for c in gs.claim_conditions(cfg, model, claim, with_noop=False)]
        for rid, name in audit_pairs(j0, ids, names):
            pairs.append((claim, rid, name))
        store[claim] = ({"j0": j0, "j1": j1}, ids)
    n = cfg["audit"]["n_rows"]
    if n > len(pairs):
        raise gs.GenStudyError("not enough pairs to audit")
    pick = np.random.default_rng(cfg["audit"]["seed"]).choice(len(pairs), size=n, replace=False)
    chosen = sorted(pairs[i] for i in pick)
    blind, key = [], {}
    for k, (claim, rid, name) in enumerate(chosen, start=1):
        conds, ids = store[claim]
        pos = ids.index(rid)
        aid = f"{prefix}-{k:03d}"
        row = rows[rid]
        blind.append(
            {
                "audit_id": aid,
                "question": row["question"],
                "gold_answers": json.loads(row["possible_answers"]),
                "answer": conds["j0"][name]["answers"][pos],
                "author_label": None,
            }
        )
        key[aid] = {
            "row_id": rid,
            "claim": claim,
            "condition": name,
            "j0": conds["j0"][name]["verdicts"][pos],
            "j1": conds["j1"][name]["verdicts"][pos] if conds["j1"] else None,
        }
    return blind, key


def audit_report(labels: list[dict], key: dict, label: str) -> dict:
    """V4 input: agreement of the author's labels with the verdicts of the chosen judge."""
    from biprism.judge import agreement

    manual = {r["audit_id"]: r["author_label"] for r in labels if r.get("author_label")}
    if len(manual) < len(key):
        raise gs.GenStudyError(f"{len(key) - len(manual)} audit rows have no author label")
    judged = {a: key[a][label] for a in manual}
    if any(v is None for v in judged.values()):
        raise gs.GenStudyError(f"the key has no {label} verdicts")
    return agreement(manual, judged)


def alias_labels(rows: dict, ids: list[str], conds: dict) -> dict[str, list[str]]:
    """J2: the alias rule of the earlier audits, a sanity check only."""
    from biprism.grading import grade_popqa

    return {
        n: [
            "correct"
            if grade_popqa(a, json.loads(rows[r]["possible_answers"])) == "correct"
            else "incorrect"
            for r, a in zip(ids, c["answers"], strict=True)
        ]
        for n, c in conds.items()
    }


def analyse_steering(
    cfg: dict,
    model: str,
    claim: str,
    rows: dict,
    run_dirs: list[str],
    label: str,
    noop_run: str | None,
    audit: dict | None,
) -> dict:
    """The PRE-CAUSAL-001 rule applied once to one claim of one model."""
    ccfg = gs.claim_config(cfg, model, claim)
    conds, ids, kl = load_conditions(run_dirs, label, noop_run)
    result = cs.evaluate_study(
        ccfg, conds, [rows[r]["group"] for r in ids], audit, alias_labels(rows, ids, conds)
    )
    _apply_soft_ambiguity(ccfg, result)
    result["kl_first_rows"] = kl
    result.update({"model": model, "claim": claim, "label": label})
    return result


def analyse_ablation(
    cfg: dict,
    model: str,
    rows: dict,
    run_dirs: list[str],
    label: str,
    noop_run: str | None,
    audit: dict | None,
) -> dict:
    ccfg = gs.claim_config(cfg, model, "N")
    conds, ids, kl = load_conditions(run_dirs, label, noop_run)
    result = gs.evaluate_ablation(ccfg, conds, [rows[r]["group"] for r in ids], audit)
    result["kl_first_rows"] = kl
    result.update({"model": model, "claim": "N", "label": label})
    return result


def _apply_soft_ambiguity(ccfg: dict, result: dict) -> None:
    """Ambiguous share between the soft and the hard limit: a decision stands only if it also
    holds with ambiguous counted as incorrect (author's rule of 2026-12-03)."""
    a = ccfg["analysis"]
    soft, tau = a.get("ambiguous_soft", a["ambiguous_max"]), a["tau"]
    labels = {}
    for t, entry in result["targets"].items():
        shares = []
        for name in (f"{t}_target_p", f"{t}_target_m", "noop"):
            counts = result["conditions"][name]["counts"]
            total = sum(counts.values())
            shares.append(counts["ambiguous"] / total if total else 1.0)
        entry["label"], entry["reason"] = gs.soft_ambiguity(
            entry["label"],
            entry["reason"],
            max(shares),
            soft,
            entry["D_ambiguous_as_incorrect"],
            tau,
            gs.STEER_LABEL_CLASS,
        )
        labels[t] = entry["label"]
    result["verdict"], result["reason"] = cs.decide_study(labels)
