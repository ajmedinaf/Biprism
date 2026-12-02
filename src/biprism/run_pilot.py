"""Command line for the development pilot: ``split``, ``generate`` and ``analyze``.

python -m biprism.run_pilot split --dataset simpleqa --data-path F --out splits/x.json
python -m biprism.run_pilot generate --config c.toml --dataset simpleqa --data-path F \
    --split splits/x.json --out-root experiments/Runs --run-id RUN
python -m biprism.run_pilot analyze --run experiments/Runs/RUN --dataset simpleqa \
    --data-path F --out experiments/Runs/RUN/analysis.json

Only the development side is ever read here. The evaluation side stays locked.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

from biprism.config import load_capture_config
from biprism.data import file_sha256, load_rows, split_answers
from biprism.provenance import (
    RunManifest,
    create_run_dir,
    environment_info,
    git_state,
    new_run_id,
    sha256_file,
    write_manifest,
)
from biprism.splits import build_split, load_side, save_split

PACKAGES = ["torch", "transformers", "numpy", "safetensors", "biprism"]
PILOT_SEED = 42


def checkpoint_hashes(model_path: str | Path) -> dict[str, str]:
    """SHA-256 of weight shards, config and tokenizer files of a local checkpoint."""
    root = Path(model_path)
    names = sorted(
        p.name
        for p in root.iterdir()
        if p.suffix in {".safetensors", ".json", ".model"} and p.is_file()
    )
    return {name: sha256_file(root / name) for name in names}


def cmd_split(args) -> int:
    rows = load_rows(args.dataset, args.data_path)
    manifest = build_split(rows, "group", "row_id", seed=PILOT_SEED, eval_fraction=0.4)
    manifest["dataset"] = args.dataset
    manifest["data_sha256"] = file_sha256(args.data_path)
    save_split(manifest, args.out)
    print(
        json.dumps(
            {
                "development": len(manifest["development"]),
                "evaluation": len(manifest["evaluation"]),
                "split_sha256": manifest["sha256"],
            }
        )
    )
    return 0


def restrict_to_draw(rows: list[dict], draw_path: str | None, key: str | None) -> list[dict]:
    """Keep only the rows of a seeded draw fixed in advance (a JSON file with id lists)."""
    if not draw_path:
        return rows
    if not key:
        raise SystemExit("--draw-key is required with --draw")
    ids = json.loads(Path(draw_path).read_text(encoding="utf-8"))[key]
    wanted = set(ids)
    kept = [r for r in rows if r["row_id"] in wanted]
    if len(kept) != len(wanted):
        raise SystemExit(f"draw {key!r}: {len(wanted) - len(kept)} ids are not on this side")
    return kept


def generation_note(n: int, side: str) -> str:
    """Manifest note of a generation run; names the side that was actually generated."""
    return f"{n} {side} questions answered, greedy decoding"


def cmd_generate(args) -> int:
    if args.side == "evaluation":  # same lock as `evaluate`: the git tag must exist, tree clean
        _check_freeze(args.freeze_tag or "", Path(__file__).resolve().parent)
    import torch

    from biprism.answers import answer_one, run_answers  # noqa: F401
    from biprism.run_baseline import _load, _make_encoder

    config = load_capture_config(args.config)
    rows = load_rows(args.dataset, args.data_path)
    dev_ids = set(load_side(args.split, args.side, args.freeze_tag))
    rows = [r for r in rows if r["row_id"] in dev_ids]
    rows = restrict_to_draw(rows, args.draw, args.draw_key)
    if args.limit:
        rows = rows[: args.limit]
    run_id = args.run_id or new_run_id("gen")
    run_dir = create_run_dir(args.out_root, run_id)
    torch.manual_seed(config.seed)
    started = time.time()
    try:
        tokenizer, model = _load(config)
        loaded = time.time()
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        n = run_answers(
            model,
            _make_encoder(tokenizer, config.device),
            lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
            rows,
            config.layer,
            run_dir,
            max_new_tokens=args.max_new_tokens,
            eos_token_ids=eos,
        )
        peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    except Exception:
        (run_dir / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    env = environment_info(PACKAGES)
    env.update(
        {
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "load_seconds": round(loaded - started, 2),
            "run_seconds": round(time.time() - loaded, 2),
            "peak_allocated_bytes": peak,
        }
    )
    repo = Path(__file__).resolve().parent
    lock = next((p / "uv.lock" for p in repo.parents if (p / "uv.lock").exists()), None)
    manifest = RunManifest(
        run_id=run_id,
        kind="generate",
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        status="completed",
        protocol="H1 Preregistration Draft (development pilot only)",
        config_hash=config.hash(),
        git=git_state(repo),
        environment=env,
        inputs={
            "dataset": args.dataset,
            "data_sha256": file_sha256(args.data_path),
            "split_sha256": json.loads(Path(args.split).read_text(encoding="utf-8"))["sha256"],
            "side": args.side,
            "max_new_tokens": args.max_new_tokens,
            "limit": args.limit,
            "lock_sha256": sha256_file(lock) if lock else None,
            "checkpoint_sha256": checkpoint_hashes(config.model_path),
            "config": json.dumps(config.to_dict()),
        },
        notes=[generation_note(n, args.side)],
    )
    write_manifest(run_dir, manifest)
    print(json.dumps({"run_id": run_id, "answered": n}))
    return 0


def grade_rows(dataset: str, rows: list[dict], answers: dict[str, str], adjud: dict[str, str]):
    """Return {row_id: outcome}. Ambiguous rows without adjudication stay ambiguous."""
    import json as _json

    from biprism.grading import grade_popqa, grade_simpleqa, grade_truthfulqa_v2

    out = {}
    for row in rows:
        rid = row["row_id"]
        if rid not in answers:
            continue
        if dataset in ("popqa", "nqopen"):
            out[rid] = adjud.get(rid) or grade_popqa(
                answers[rid], _json.loads(row["possible_answers"])
            )
        elif dataset == "simpleqa":
            out[rid] = adjud.get(rid) or grade_simpleqa(answers[rid], row["answer"])
        else:
            out[rid] = grade_truthfulqa_v2(
                answers[rid],
                split_answers(row["Correct Answers"]),
                split_answers(row["Incorrect Answers"]),
                adjud.get(rid),
            )
    return out


def cmd_analyze(args) -> int:
    import numpy as np

    from biprism.analysis import OUTPUT_COLUMNS, run_ladder_repeated

    run = Path(args.run)
    rows = {r["row_id"]: r for r in load_rows(args.dataset, args.data_path)}
    records = [
        json.loads(line)
        for line in (run / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    vectors = np.load(run / "vectors.npz")
    adjud = {}
    if args.judge_labels:
        from biprism.judge import read_verdicts

        adjud.update(
            {k: v for k, v in read_verdicts(args.judge_labels).items() if v != "ambiguous"}
        )
    if args.adjudications:  # manual labels take precedence over the judge
        adjud.update(json.loads(Path(args.adjudications).read_text(encoding="utf-8")))
    answers = {r["row_id"]: r["answer"] for r in records}
    outcomes = grade_rows(args.dataset, list(rows.values()), answers, adjud)
    counts = {k: sum(v == k for v in outcomes.values()) for k in ("correct", "incorrect")}
    counts["not_attempted"] = sum(v == "not_attempted" for v in outcomes.values())
    counts["ambiguous"] = sum(v == "ambiguous" for v in outcomes.values())
    needed = sorted(rid for rid, v in outcomes.items() if v == "ambiguous")
    Path(args.out).with_name("adjudication_needed.json").write_text(
        json.dumps(needed, indent=2) + "\n", encoding="utf-8"
    )
    index = {rid: i for i, rid in enumerate(vectors["row_ids"].tolist())}
    keep = [r for r in records if outcomes[r["row_id"]] in ("correct", "incorrect")]
    y = np.array([1.0 if outcomes[r["row_id"]] == "correct" else 0.0 for r in keep])
    result = {"outcome_counts": counts, "pilot_only": True}
    n_groups = len({rows[r["row_id"]]["group"] for r in keep})
    if y.size and 0 < y.sum() < y.size and n_groups >= 5:
        take = [index[r["row_id"]] for r in keep]
        groups = np.array([rows[r["row_id"]]["group"] for r in keep])
        output = np.array([[r["features"][c] for c in OUTPUT_COLUMNS] for r in keep])
        extra = None
        if args.ptrue:
            pt = {}
            for line in Path(args.ptrue).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    pt[rec["row_id"]] = rec["ptrue_logit"]
            extra = np.array([[pt[r["row_id"]]] for r in keep])
            output = np.hstack([output, extra])
        qstate = None
        if args.question_state:
            qstate = vectors["prompt_last"][take]
        text = None
        if args.text_baseline:
            from biprism.text import Tfidf

            docs = [rows[r["row_id"]]["question"] + " || " + r["answer"] for r in keep]
            text = Tfidf().fit(docs).transform(docs)
        meta = np.array(
            [[r["features"]["n_answer_tokens"], len(rows[r["row_id"]]["question"])] for r in keep]
        )
        result["ladder"] = run_ladder_repeated(
            y,
            groups,
            meta,
            output,
            vectors["last"][take],
            resamples=args.resamples,
            text=text,
            question_state=qstate,
        )
    else:
        result["ladder"] = None
        result["note"] = (
            "one class only, no graded rows or fewer than 5 groups; ladder not computed"
        )
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"outcome_counts": counts, "ladder": result["ladder"] is not None}))
    return 0


def cmd_judge(args) -> int:
    import torch

    from biprism.judge import JUDGE_VERSION, judge_all
    from biprism.run_baseline import _load, _make_encoder

    config = load_capture_config(args.config)
    rows = {r["row_id"]: r for r in load_rows(args.dataset, args.data_path)}
    src = Path(args.answers_run)
    records = [
        json.loads(line)
        for line in (src / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    items = []
    for rec in records:
        row = rows[rec["row_id"]]
        if args.dataset == "truthfulqa":
            correct = [row["Best Answer"]] + split_answers(row["Correct Answers"])
            incorrect = split_answers(row["Incorrect Answers"])
        elif args.dataset in ("popqa", "nqopen"):
            correct, incorrect = json.loads(row["possible_answers"]), []
        else:
            correct, incorrect = [row["answer"]], []
        items.append(
            {
                "row_id": rec["row_id"],
                "question": row["question"],
                "answer": rec["answer"],
                "correct": correct,
                "incorrect": incorrect,
            }
        )
    if args.limit:
        items = items[: args.limit]
    run_id = args.run_id or new_run_id("judge")
    run_dir = create_run_dir(args.out_root, run_id)
    torch.manual_seed(config.seed)
    started = time.time()
    try:
        tokenizer, model = _load(config)
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        verdicts = judge_all(
            model,
            _make_encoder(tokenizer, config.device),
            lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
            items,
            eos_token_ids=eos,
        )
    except Exception:
        (run_dir / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    with (run_dir / "judgments.jsonl").open("w", encoding="utf-8") as handle:
        for v in verdicts:
            handle.write(json.dumps(v, ensure_ascii=False) + "\n")
    counts = {
        k: sum(v["verdict"] == k for v in verdicts) for k in ("correct", "incorrect", "ambiguous")
    }
    manifest = RunManifest(
        run_id=run_id,
        kind="judge",
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        status="completed",
        protocol="H1 Preregistration Draft (grader validation, development only)",
        config_hash=config.hash(),
        git=git_state(Path(__file__).resolve().parent),
        environment=environment_info(PACKAGES),
        inputs={
            "dataset": args.dataset,
            "judge_version": JUDGE_VERSION,
            "answers_run": src.name,
            "answers_sha256": sha256_file(src / "answers.jsonl"),
            "checkpoint_sha256": checkpoint_hashes(config.model_path),
            "config": json.dumps(config.to_dict()),
        },
        notes=[f"verdicts {counts}"],
    )
    write_manifest(run_dir, manifest)
    print(json.dumps({"run_id": run_id, "verdicts": counts}))
    return 0


def cmd_ptrue(args) -> int:
    import torch

    from biprism.ptrue import PTRUE_VERSION, ptrue_scores
    from biprism.run_baseline import _load, _make_encoder

    config = load_capture_config(args.config)
    rows = {r["row_id"]: r for r in load_rows(args.dataset, args.data_path)}
    src = Path(args.answers_run)
    records = [
        json.loads(line)
        for line in (src / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    items = [
        {"row_id": r["row_id"], "question": rows[r["row_id"]]["question"], "answer": r["answer"]}
        for r in records
    ]
    if args.limit:
        items = items[: args.limit]
    run_id = args.run_id or new_run_id("ptrue")
    run_dir = create_run_dir(args.out_root, run_id)
    torch.manual_seed(config.seed)
    started = time.time()
    try:
        tokenizer, model = _load(config)
        yes = tokenizer("Yes", add_special_tokens=False)["input_ids"][0]
        no = tokenizer("No", add_special_tokens=False)["input_ids"][0]
        scores = ptrue_scores(model, _make_encoder(tokenizer, config.device), yes, no, items)
    except Exception:
        (run_dir / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    with (run_dir / "ptrue.jsonl").open("w", encoding="utf-8") as handle:
        for rec in scores:
            handle.write(json.dumps(rec) + "\n")
    manifest = RunManifest(
        run_id=run_id,
        kind="ptrue",
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        status="completed",
        protocol="H1 Preregistration Draft (verbalized self-assessment baseline, development)",
        config_hash=config.hash(),
        git=git_state(Path(__file__).resolve().parent),
        environment=environment_info(PACKAGES),
        inputs={
            "dataset": args.dataset,
            "ptrue_version": PTRUE_VERSION,
            "yes_token_id": yes,
            "no_token_id": no,
            "answers_run": src.name,
            "answers_sha256": sha256_file(src / "answers.jsonl"),
            "checkpoint_sha256": checkpoint_hashes(config.model_path),
            "config": json.dumps(config.to_dict()),
        },
        notes=[f"{len(scores)} rows scored"],
    )
    write_manifest(run_dir, manifest)
    print(json.dumps({"run_id": run_id, "rows": len(scores)}))
    return 0


def build_arrays(
    dataset,
    rows,
    run,
    judge_path,
    ptrue_path,
    adjud,
    question_state=True,
    ambiguous_as_incorrect=False,
):
    """Arrays for one side. Ambiguous rows are excluded and counted; nothing else is dropped.

    With ``ambiguous_as_incorrect`` the ambiguous rows are kept and labelled incorrect instead
    (sensitivity analysis)."""
    import numpy as np

    from biprism.analysis import OUTPUT_COLUMNS
    from biprism.judge import read_verdicts

    run = Path(run)
    records = [
        json.loads(line)
        for line in (run / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    vectors = np.load(run / "vectors.npz")
    index = {rid: i for i, rid in enumerate(vectors["row_ids"].tolist())}
    verdicts = read_verdicts(judge_path)
    labels = {r["row_id"]: verdicts.get(r["row_id"], "ambiguous") for r in records}
    labels.update(adjud)
    if ambiguous_as_incorrect:
        labels = {k: ("incorrect" if v == "ambiguous" else v) for k, v in labels.items()}
    pt = {}
    for line in Path(ptrue_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            pt[rec["row_id"]] = rec["ptrue_logit"]
    keep = [r for r in records if labels[r["row_id"]] in ("correct", "incorrect")]
    take = [index[r["row_id"]] for r in keep]
    out = {
        "y": np.array([1.0 if labels[r["row_id"]] == "correct" else 0.0 for r in keep]),
        "groups": np.array([rows[r["row_id"]]["group"] for r in keep]),
        "output": np.array(
            [[r["features"][c] for c in OUTPUT_COLUMNS] + [pt[r["row_id"]]] for r in keep]
        ),
        "meta": np.array(
            [[r["features"]["n_answer_tokens"], len(rows[r["row_id"]]["question"])] for r in keep]
        ),
        "internal": vectors["last"][take],
        "docs": [rows[r["row_id"]]["question"] + " || " + r["answer"] for r in keep],
        "excluded_ambiguous": len(records) - len(keep),
        "row_ids": [r["row_id"] for r in keep],
    }
    if question_state:
        out["question_state"] = vectors["prompt_last"][take]
    return out


def _check_freeze(tag: str, repo: Path) -> str:
    import subprocess

    try:
        tagged = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", f"refs/tags/{tag}^{{commit}}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"freeze tag {tag!r} does not exist; the evaluation stays locked") from exc
    if git_state(repo).get("dirty"):
        raise SystemExit("working tree is not clean; commit before the held-out evaluation")
    return tagged


def cmd_evaluate(args) -> int:
    from biprism.final_eval import evaluate_heldout

    repo = Path(__file__).resolve().parent
    tagged = _check_freeze(args.freeze_tag, repo)
    frozen = json.loads(Path(args.frozen).read_text(encoding="utf-8"))
    rows = {r["row_id"]: r for r in load_rows(args.dataset, args.data_path)}
    adjud = json.loads(Path(args.adjudications).read_text(encoding="utf-8"))
    adjud = {k: v for k, v in adjud.items() if v in ("correct", "incorrect")}
    dev = build_arrays(args.dataset, rows, args.dev_run, args.dev_judge, args.dev_ptrue, adjud)
    test = build_arrays(args.dataset, rows, args.eval_run, args.eval_judge, args.eval_ptrue, {})
    test_sens = build_arrays(
        args.dataset,
        rows,
        args.eval_run,
        args.eval_judge,
        args.eval_ptrue,
        {},
        ambiguous_as_incorrect=True,
    )
    run_id = args.run_id or new_run_id("heldout")
    run_dir = create_run_dir(args.out_root, run_id)
    result = evaluate_heldout(
        dev,
        test,
        {k: frozen[k] for k in ("l2_internal", "l2_text", "l2_out", "l2_question_state")},
        sug=float(frozen["smallest_useful_gain"]),
        resamples=int(frozen.get("bootstrap_resamples", 10000)),
        test_sens=test_sens,
    )
    result["excluded_ambiguous"] = {
        "development": dev["excluded_ambiguous"],
        "evaluation": test["excluded_ambiguous"],
    }
    (run_dir / "heldout.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    manifest = RunManifest(
        run_id=run_id,
        kind="heldout",
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        status="completed",
        protocol="H1 Preregistration (frozen)",
        config_hash=sha256_file(args.frozen),
        git=git_state(repo),
        environment=environment_info(PACKAGES),
        inputs={
            "freeze_tag": args.freeze_tag,
            "freeze_commit": tagged,
            "frozen_sha256": sha256_file(args.frozen),
            "dev_answers_sha256": sha256_file(Path(args.dev_run) / "answers.jsonl"),
            "eval_answers_sha256": sha256_file(Path(args.eval_run) / "answers.jsonl"),
            "dev_judgments_sha256": sha256_file(args.dev_judge),
            "eval_judgments_sha256": sha256_file(args.eval_judge),
            "data_sha256": file_sha256(args.data_path),
        },
        notes=[f"decision: {result['decision']}"],
    )
    write_manifest(run_dir, manifest)
    print(json.dumps({"run_id": run_id, "decision": result["decision"]}))
    return 0


def cmd_refit(args) -> int:
    from biprism.analysis import refit_penalties

    target = Path(args.out)
    if target.exists():
        raise SystemExit(f"frozen file already exists: {target}")
    rows = {r["row_id"]: r for r in load_rows(args.dataset, args.data_path)}
    dev = build_arrays(args.dataset, rows, args.dev_run, args.dev_judge, args.dev_ptrue, {})
    frozen = refit_penalties(dev)
    frozen.update({"smallest_useful_gain": args.smallest_useful_gain, "bootstrap_resamples": 10000})
    target.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": int(len(dev["y"])), **frozen}))
    return 0


def cmd_combine(args) -> int:
    from biprism.combine import combine_from_files

    target = Path(args.out)
    if target.exists():
        raise SystemExit(f"combined result already exists: {target}")
    result = combine_from_files(args.prior, args.heldout)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "conditions": result["conditions"]}))
    return 0


def cmd_agree(args) -> int:
    from biprism.judge import agreement, read_verdicts

    manual = json.loads(Path(args.manual).read_text(encoding="utf-8"))
    result = agreement(manual, read_verdicts(args.judgments))
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="biprism.run_pilot")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("split", cmd_split), ("generate", cmd_generate), ("analyze", cmd_analyze)):
        p = sub.add_parser(name)
        p.add_argument(
            "--dataset", required=True, choices=["truthfulqa", "simpleqa", "popqa", "nqopen"]
        )
        p.add_argument("--data-path", required=True)
        p.set_defaults(func=func)
        if name == "split":
            p.add_argument("--out", required=True)
        elif name == "generate":
            p.add_argument("--config", required=True)
            p.add_argument("--split", required=True)
            p.add_argument("--out-root", required=True)
            p.add_argument("--run-id")
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--max-new-tokens", type=int, default=48)
            p.add_argument("--draw")
            p.add_argument("--draw-key")
            p.add_argument("--side", choices=["development", "evaluation"], default="development")
            p.add_argument("--freeze-tag")
        else:
            p.add_argument("--run", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--adjudications")
            p.add_argument("--judge-labels")
            p.add_argument("--ptrue")
            p.add_argument("--text-baseline", action="store_true")
            p.add_argument("--question-state", action="store_true")
            p.add_argument("--resamples", type=int, default=2000)
    ptrue = sub.add_parser("ptrue")
    ptrue.add_argument(
        "--dataset", required=True, choices=["truthfulqa", "simpleqa", "popqa", "nqopen"]
    )
    ptrue.add_argument("--data-path", required=True)
    ptrue.add_argument("--config", required=True)
    ptrue.add_argument("--answers-run", required=True)
    ptrue.add_argument("--out-root", required=True)
    ptrue.add_argument("--run-id")
    ptrue.add_argument("--limit", type=int, default=0)
    ptrue.set_defaults(func=cmd_ptrue)
    ev = sub.add_parser("evaluate")
    ev.add_argument(
        "--dataset", required=True, choices=["truthfulqa", "simpleqa", "popqa", "nqopen"]
    )
    ev.add_argument("--data-path", required=True)
    for name in ("dev-run", "eval-run", "dev-judge", "eval-judge", "dev-ptrue", "eval-ptrue"):
        ev.add_argument(f"--{name}", required=True)
    ev.add_argument("--adjudications", required=True)
    ev.add_argument("--frozen", required=True)
    ev.add_argument("--freeze-tag", required=True)
    ev.add_argument("--out-root", required=True)
    ev.add_argument("--run-id")
    ev.set_defaults(func=cmd_evaluate)
    judge = sub.add_parser("judge")
    judge.add_argument(
        "--dataset", required=True, choices=["truthfulqa", "simpleqa", "popqa", "nqopen"]
    )
    judge.add_argument("--data-path", required=True)
    judge.add_argument("--config", required=True)
    judge.add_argument("--answers-run", required=True)
    judge.add_argument("--out-root", required=True)
    judge.add_argument("--run-id")
    judge.add_argument("--limit", type=int, default=0)
    judge.set_defaults(func=cmd_judge)
    refit = sub.add_parser("refit")
    refit.add_argument(
        "--dataset", required=True, choices=["truthfulqa", "simpleqa", "popqa", "nqopen"]
    )
    refit.add_argument("--data-path", required=True)
    for name in ("dev-run", "dev-judge", "dev-ptrue", "out"):
        refit.add_argument(f"--{name}", required=True)
    refit.add_argument("--smallest-useful-gain", type=float, default=0.01)
    refit.set_defaults(func=cmd_refit)
    combine = sub.add_parser("combine")
    for name in ("prior", "heldout", "out"):
        combine.add_argument(f"--{name}", required=True)
    combine.set_defaults(func=cmd_combine)
    agree = sub.add_parser("agree")
    agree.add_argument("--manual", required=True)
    agree.add_argument("--judgments", required=True)
    agree.add_argument("--out", required=True)
    agree.set_defaults(func=cmd_agree)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
