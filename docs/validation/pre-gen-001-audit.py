"""PRE-GEN-001 evidence audit (read-only, standard library only).

python pre-gen-001-audit.py REPO_ROOT LAB_ROOT [OUT.json]

Reconciles the frozen files, the run folders, the sample, the judge assignments, the result files and
the conclusion manifest against each other and against the pre-registered configuration. Nothing is
written except the optional JSON report. No KEY file is opened or hashed (only size and mtime are
listed). The decision rules are NOT re-implemented here; the script only checks that each stored label
is consistent with the numbers stored next to it, and recomputes the point estimates from raw verdicts.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

CLAIMS = {  # (model, claim) -> (frozen vector file, expected conditions are read from the config)
    ("G4", "L"): "gen-G4-L.npz",
    ("G4", "M"): "gen-G4-C.npz",
    ("G4", "N"): "gen-G4-C.npz",
    ("G1", "C"): "gen-G1-C.npz",
    ("X", "C"): "gen-X-C.npz",
}
ABORTED_NAMES = ("gen-dev-G1-popqa-gpu-lost-1152", "gen-X-C-q16_random1_p-reboot-0229")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main(argv: list[str]) -> int:
    repo, lab = Path(argv[1]), Path(argv[2])
    problems: list[str] = []
    info: dict = {}
    cfg_path = repo / "configs" / "gen_study_1.toml"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_sha = sha(cfg_path)
    freeze = json.loads((repo / "docs/preregistration/PRE-GEN-001-freeze.json").read_text())
    expected_frozen_sha = {Path(f["path"]).name: f["sha256"] for f in freeze["files"]}
    draw = json.loads((repo / "docs/validation/pre-causal-001-draw.json").read_text())
    study_ids = draw["study"] if isinstance(draw.get("study"), list) else draw["study"]["ids"]
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "gen-freeze-1^{commit}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    info["freeze_commit"] = commit

    # 1. frozen files against the freeze manifest (bytes as on disk; CRLF variant for the draw)
    frozen = {"matches": 0, "mismatches": []}
    for f in freeze["files"]:
        p = (repo if f["path"].startswith(("configs", "docs")) else lab) / f["path"]
        if not p.exists():
            frozen["mismatches"].append([f["path"], "missing"])
            continue
        got = sha(p)
        if got == f["sha256"]:
            frozen["matches"] += 1
        else:
            alt = hashlib.sha256(
                p.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            ).hexdigest()
            if alt == f["sha256"]:
                frozen["matches"] += 1  # LF checkout of a CRLF-hashed file (documented in EXP-020)
            else:
                frozen["mismatches"].append([f["path"], "hash differs"])
    diff = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "diff",
            "--stat",
            "gen-freeze-1",
            "--",
            "configs",
            "docs/preregistration/PRE-GEN-001.md",
            "docs/preregistration/PRE-GEN-001-runbook.md",
            "docs/validation/pre-gen-001-draw.json",
            "docs/validation/pre-causal-001-draw.json",
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    frozen["tracked_frozen_files_changed_since_tag"] = diff or "none"
    info["frozen_files"] = frozen
    problems += [f"frozen: {m}" for m in frozen["mismatches"]]

    # 2. run folders
    runs_root = lab / "experiments" / "Runs"
    expected_runs: dict[str, dict] = {}
    for (model, claim), vec in CLAIMS.items():
        names = {
            ("G4", "L"): [f"{a}{n}_target_{s}" for n in (9, 26, 30) for a in "aq" for s in "mp"],
            ("G4", "M"): [f"{a}{n}_target_{s}" for n in (13, 17, 21) for a in "aq" for s in "mp"],
            ("G4", "N"): [f"{a}{n}_ablate" for n in (13, 17, 21) for a in "aq"],
            ("G1", "C"): [f"{a}{n}_target_{s}" for n in (10, 13, 16) for a in "aq" for s in "mp"],
            ("X", "C"): [f"{a}{n}_target_{s}" for n in (12, 16, 20) for a in "aq" for s in "mp"],
        }[(model, claim)]
        for c in names:
            expected_runs[f"gen-{model}-{claim}-{c}"] = {
                "model": model,
                "claim": claim,
                "cond": c,
                "vec": vec,
            }
    for d in ("shuffled", "orthogonal", "random1", "random2", "random3", "random4", "random5"):
        for s in "mp":
            name = f"gen-X-C-q16_{d}_{s}" + ("-r2" if (d, s) == ("random1", "p") else "")
            expected_runs[name] = {
                "model": "X",
                "claim": "C",
                "cond": f"q16_{d}_{s}",
                "vec": "gen-X-C.npz",
                "block": "controls",
            }
    for m, claim in (("G1", "C"), ("X", "C")):
        expected_runs[f"gen-{m}-C-noop"] = {
            "model": m,
            "claim": "C",
            "cond": "noop",
            "vec": CLAIMS[(m, claim)],
        }
    judge_of = {"G4": "X", "G1": "X", "X": "G4"}
    run_report = {"checked": 0, "ok": 0}
    for name, e in expected_runs.items():
        run_report["checked"] += 1
        d = runs_root / name
        errs = []
        man_p = d / "manifest.json"
        if not man_p.exists():
            problems.append(f"run {name}: no manifest")
            continue
        man = json.loads(man_p.read_text())
        inp = man["inputs"]
        if man["git"]["commit"] != commit or man["git"]["dirty"]:
            errs.append("commit/dirty")
        if inp.get("freeze_tag") != "gen-freeze-1":
            errs.append("freeze tag")
        if inp.get("gen_config_sha256") != cfg_sha:
            errs.append("config hash")
        if inp.get("model") != e["model"] or inp.get("claim") != e["claim"]:
            errs.append("model/claim")
        if inp.get("frozen_sha256") != expected_frozen_sha.get(e["vec"]):
            errs.append("frozen vectors hash")
        if inp.get("conditions") != [e["cond"]]:
            errs.append(f"conditions {inp.get('conditions')}")
        if e.get("block") == "controls" and (
            inp.get("block") != "controls" or inp.get("target") != "q16"
        ):
            errs.append("controls block/target")
        sample = json.loads((d / "sample.json").read_text())["row_ids"]
        if sample != study_ids:
            errs.append("sample differs from the frozen study draw")
        ans_p = d / f"answers_{e['cond']}.jsonl"
        j1_p = d / f"answers_{e['cond']}.j1.jsonl"
        if not ans_p.exists() or not j1_p.exists():
            errs.append("answers or j1 missing")
        else:
            a, j = lines(ans_p), lines(j1_p)
            if [r["row_id"] for r in a] != study_ids or [r["row_id"] for r in j] != study_ids:
                errs.append("row ids/order differ from the sample")
            if not {r["verdict"] for r in a + j} <= {"correct", "incorrect", "ambiguous"}:
                errs.append("verdict values")
        if errs:
            problems.append(f"run {name}: {'; '.join(errs)}")
        else:
            run_report["ok"] += 1
    info["runs"] = run_report

    # 3. no-op reuse for G4
    copy, orig = runs_root / "gen-g4-causal1-copy", runs_root / "causal1-noop"
    noop = {}
    if copy.exists() and orig.exists():
        ca = [(r["row_id"], r["answer"]) for r in lines(copy / "answers_noop.jsonl")]
        oa = [(r["row_id"], r["answer"]) for r in lines(orig / "answers_noop.jsonl")]
        noop["copy_equals_causal1_noop"] = ca == oa
        noop["rows"] = len(ca)
        noop["copy_has_j1"] = (copy / "answers_noop.j1.jsonl").exists()
        if ca != oa or not noop["copy_has_j1"]:
            problems.append("G4 no-op copy differs from causal1-noop or has no J1")
    else:
        problems.append("G4 no-op copy or causal1-noop missing")
    info["g4_noop"] = noop

    # 4. judge assignments in the rejudge logs
    judges = {}
    for lg in sorted((lab / "experiments" / "Logs").glob("gen-*.json")):
        if "rejudge" not in lg.name and "judged-by" not in lg.name and "judges" not in lg.name:
            continue
        j = json.loads(lg.read_text())
        models = set()
        for f in j.get("files", []):
            p = Path(f).parent.name
            for m in ("G4", "G1", "X", "g4"):
                if (
                    f"-{m}-" in p
                    or p.startswith(f"gen-{m}-")
                    or p.endswith(f"-{m}")
                    or f"gen-eval-{m}" in p
                    or f"gen-dev-{m}" in p
                ):
                    models.add(m.upper())
        judges[lg.name] = {"judge_model": j.get("judge_model"), "answering_models": sorted(models)}
        for m in models:
            if judge_of[m] != j.get("judge_model"):
                problems.append(
                    f"judge assignment: {lg.name} judged {m} with {j.get('judge_model')}"
                )
    info["judge_assignments"] = judges

    # 5. result files: consistency, point estimates from raw verdicts, aborted runs excluded
    res_dir = lab / "experiments" / "Results" / "gen"
    tau = cfg["analysis"]["tau"]
    audit_min_a, audit_min_k = cfg["audit"]["min_agreement"], cfg["audit"]["min_kappa"]

    def verdicts(run: str, cond: str, label: str) -> dict[str, str]:
        p = (
            runs_root
            / run
            / (f"answers_{cond}.jsonl" if label == "j0" else f"answers_{cond}.j1.jsonl")
        )
        return {r["row_id"]: r["verdict"] for r in lines(p)}

    def runs_for(model: str, claim: str, cond: str) -> str:
        if cond == "noop":
            return "gen-g4-causal1-copy" if model == "G4" else f"gen-{model}-C-noop"
        return f"gen-{model}-{claim}-{cond}"

    def point(model: str, claim: str, t: str, label: str) -> float | None:
        if claim == "N":
            ab = verdicts(runs_for(model, claim, f"{t}_ablate"), f"{t}_ablate", label)
            base = verdicts(runs_for(model, claim, "noop"), "noop", label)
            both = [r for r in ab if ab[r] != "ambiguous" and base[r] != "ambiguous"]
            if not both:
                return None
            return sum(ab[r] == "correct" for r in both) / len(both) - sum(
                base[r] == "correct" for r in both
            ) / len(both)
        p = verdicts(runs_for(model, claim, f"{t}_target_p"), f"{t}_target_p", label)
        m = verdicts(runs_for(model, claim, f"{t}_target_m"), f"{t}_target_m", label)
        both = [r for r in p if p[r] != "ambiguous" and m[r] != "ambiguous"]
        if not both:
            return None
        return sum(p[r] == "correct" for r in both) / len(both) - sum(
            m[r] == "correct" for r in both
        ) / len(both)

    results = {}
    class_counts = {}
    for f in sorted(res_dir.glob("steer-*.json")):
        r = json.loads(f.read_text())
        key = f.stem
        errs = []
        model, claim, label = r["model"], r["claim"], r["label"]
        if r.get("gen_config_sha256") != cfg_sha:
            errs.append("config hash")
        if not f.stem.startswith(f"steer-{model}-{claim}-{label}"):
            errs.append("file name vs content")
        for t, v in r["targets"].items():
            d = v.get("D") or v.get("A")
            rep = {
                "label": v["label"],
                "validity_problems": v.get("validity_problems"),
                "interval": [d["lo95"], d["hi95"]] if d else None,
            }
            class_counts.setdefault(key, Counter())[v["label"]] += 1
            if v["label"] == "negative":
                if not (d and d["lo95"] > -tau and d["hi95"] < tau):
                    errs.append(f"{t}: negative but interval not inside tau")
                if v.get("validity_problems") or v.get("side_effect_problems"):
                    errs.append(f"{t}: negative with validity or side-effect problems")
            try:
                est = point(model, claim, t, label)
                rep["point_from_raw"] = est
                if est is not None and d and abs(est - d["estimate"]) > 1e-9:
                    errs.append(f"{t}: stored estimate {d['estimate']:.6f} vs raw {est:.6f}")
            except Exception as ex:  # noqa: BLE001 - report and go on
                errs.append(f"{t}: raw recompute failed ({ex})")
            results.setdefault(key, {})[t] = rep
        used = set(r.get("conditions", {}))
        if any(n in str(used) for n in ABORTED_NAMES):
            errs.append("aborted run referenced")
        if (
            key.endswith("-controls")
            and len([c for c in used if c.startswith("q16_") and "target" not in c]) != 14
        ):
            errs.append("controls file does not hold the 14 control conditions")
        a = r.get("audit") or {}
        if a:
            a_ok = (a.get("agreement") or 0) >= audit_min_a and (
                a.get("cohen_kappa") or 0
            ) >= audit_min_k
            results[key]["_audit"] = {
                "agreement": a.get("agreement"),
                "kappa": a.get("cohen_kappa"),
                "passes_V4": a_ok,
            }
        if errs:
            problems += [f"result {key}: {x}" for x in errs]
    info["results"] = results
    info["target_class_counts"] = {k: dict(v) for k, v in class_counts.items()}

    # 6. conclusion manifest
    man_p = res_dir / "conclude-manifest.json"
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    mrep = {}
    for sect in ("predictive", "causal"):
        for unit, files in manifest[sect].items():
            for lab_name, p in files.items():
                path = Path(p)
                ok = path.exists()
                exp = {
                    "predictive": (unit, "nqopen"),
                    "causal": tuple(unit.replace("G-", "").split(":")),
                }[sect]
                if ok and sect == "predictive":
                    ok = f"pred-{unit}-nqopen-{lab_name}" in path.name
                if ok and sect == "causal":
                    claim, model = exp
                    ok = path.name.startswith(f"steer-{model}-{claim}-{lab_name}")
                mrep[f"{sect}:{unit}:{lab_name}"] = {"file": path.name, "ok": ok}
                if not ok:
                    problems.append(f"manifest {sect}:{unit}:{lab_name} -> {path.name}")
    info["conclude_manifest"] = mrep

    # 7. aborted folders, KEY metadata, labelled audit files
    ab = lab / "experiments" / "Runs-aborted"
    info["runs_aborted"] = sorted(p.name for p in ab.iterdir()) if ab.exists() else []
    aud = lab / "experiments" / "Labels" / "gen-audit"
    info["audit_files"] = {
        p.name: {
            "bytes": p.stat().st_size,
            **({"sha256": sha(p)} if "KEY" not in p.name else {"hashed": False}),
        }
        for p in sorted(aud.glob("*.json"))
    }
    out = {"problems": problems, **info}
    text = json.dumps(out, indent=2, default=str)
    if len(argv) > 3:
        Path(argv[3]).write_text(text + "\n", encoding="utf-8")
    print(json.dumps({"problems": len(problems), "details": problems[:40]}, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
