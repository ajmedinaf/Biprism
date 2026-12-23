"""Staged commands for a RAG study: prepare, generate, sample, judge, consistency, label, analyze."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from biprism.rag import COMMANDS, stages
from biprism.rag.config import StudyConfig, load_study
from biprism.rag.store import Stage, check_stage, read_jsonl, sha256, write_jsonl
from biprism.runner.config import RunnerError

SETS = {"main": stages.MAIN_SETS, "reserve": stages.RESERVE_SETS, "pilot": stages.PILOT_SETS}
SHEET_SEED = 20270108
JUDGE_AUDIT = 100


def _generator(config: StudyConfig, args: argparse.Namespace) -> Any:
    if args.endpoint:
        from biprism.runner.endpoint import EndpointGenerator

        return EndpointGenerator(args.endpoint, config["model"]["id"], logprobs=args.logprobs)
    from biprism.runner.hf_generate import HFGenerator

    model = config["model"]
    return HFGenerator.from_directory(args.model_dir, model["id"], model["layer"], args.device)


def _judge(config: StudyConfig, args: argparse.Namespace):
    from biprism.core.modelio import eos_ids, load_model, make_encoder
    from biprism.judge import judge_all

    tokenizer, model = load_model(args.model_dir, config["judge"]["id"], device=args.device)
    encode = make_encoder(tokenizer, args.device)

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True)

    return lambda items: judge_all(model, encode, decode, items, eos_ids(model))


def _gate(run: Path) -> dict[str, Any]:
    from biprism.rag.analysis import judge_gate

    check_stage(run / "labels-cal-audit")
    blind = {r["id"]: r["label"] for r in read_jsonl(run / "labels-cal-audit/labels.jsonl")}
    verdicts = read_jsonl(run / "verdicts/verdicts.jsonl")
    judged = {r["row_id"].removeprefix("ctx:"): r["verdict"] for r in verdicts}
    return judge_gate({k: judged[k] for k in blind}, blind)


def _analyze(config: StudyConfig, args: argparse.Namespace) -> int:
    from biprism.rag import analysis
    from biprism.rag.report import render

    runs = [args.run, *args.extra_run]
    gate = _gate(args.run)
    table = analysis.load_table(runs, cal_labels=None if gate["passed"] else "labels-cal")
    inputs = {
        f"{run.name}/{path.parent.name}": sha256(path)
        for run in runs
        for path in sorted(run.glob("*/stage.json"))
        if not path.parent.name.startswith("analysis")
    }
    stage = Stage(args.run / args.name, "analyze", {**inputs, "config": config.config_sha256})
    record = analysis.analyze(table, gate, config["decision"])
    if args.curve:
        record["learning_curve"] = analysis.learning_curve(table, config["decision"])
    text = json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False)
    stage.path("result.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    stage.path("report.md").write_text(
        render(config["study"]["id"], record), encoding="utf-8", newline="\n"
    )
    stage.close(verdict=record["decision"]["verdict"])
    print(f"verdict: {record['decision']['verdict']}")
    return 0


def _sheet(args: argparse.Namespace) -> int:
    sets = {
        "test": ("TEST-A", "TEST-B", "RESERVE-A", "RESERVE-B"),
        "cal": ("CAL",),
        "cal-audit": ("CAL",),
        "pilot": stages.PILOT_SETS,
    }[args.which]
    limit = JUDGE_AUDIT if args.which == "cal-audit" else None
    rows = stages.label_sheet(args.run, sets, SHEET_SEED, limit)
    write_jsonl(args.run / f"sheet-{args.which}.jsonl", rows)
    print(f"{len(rows)} rows")
    return 0


def _label(args: argparse.Namespace) -> int:
    """Labels file: one ``<row> <c|i|a>`` per line, with the row numbers of the sheet."""
    sheet = read_jsonl(args.run / f"sheet-{args.which}.jsonl")
    names = {"c": "correct", "i": "incorrect", "a": "ambiguous"}
    by_row = {}
    for line in args.labels.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            row, code = line.split()
            if int(row) in by_row:
                raise RunnerError(f"row {row} has two labels")
            by_row[int(row)] = names.get(code, code)
    ids = {r["row"]: r["id"] for r in sheet}
    if set(by_row) != set(ids):
        raise RunnerError("the labels file must cover every row of the sheet once")
    labels = {ids[row]: value for row, value in by_row.items()}
    stages.import_labels(args.run, f"labels-{args.which}", sheet, labels, args.source)
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="biprism", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        p = sub.add_parser(name)
        p.add_argument("--config", required=True, type=Path)
        p.add_argument("--run", required=True, type=Path, help="run directory (write-once stages)")
        if name == "prepare":
            p.add_argument("--work", required=True, type=Path, help="folder with the two indexes")
            p.add_argument("--sets", choices=SETS, default="main")
        if name in ("batching", "generate", "sample", "judge", "consistency"):
            p.add_argument("--model-dir", default="", help="local directory of the model")
            p.add_argument("--device", default="cuda")
        if name in ("batching", "generate", "sample"):
            p.add_argument("--endpoint", help="OpenAI-compatible base URL, instead of weights")
            p.add_argument("--logprobs", action=argparse.BooleanOptionalAction, default=True)
        if name in ("sheet", "label"):
            p.add_argument("--which", required=True, choices=("test", "cal", "cal-audit", "pilot"))
        if name == "label":
            p.add_argument("--labels", required=True, type=Path)
            p.add_argument("--source", required=True, help="who labelled, recorded as given")
        if name == "analyze":
            p.add_argument("--extra-run", action="append", type=Path, default=[])
            p.add_argument("--name", default="analysis")
            p.add_argument("--curve", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = load_study(args.config)
        if args.command == "prepare":
            stages.prepare(config, args.work, args.run, SETS[args.sets])
        elif args.command == "batching":
            print(json.dumps(stages.batching(config, args.run, _generator(config, args))))
        elif args.command == "generate":
            stages.generate(config, args.run, _generator(config, args))
        elif args.command == "sample":
            stages.sample(config, args.run, _generator(config, args))
        elif args.command == "judge":
            stages.judge(config, args.run, _judge(config, args))
        elif args.command == "consistency":
            from biprism.rag.nli import load_relation

            stages.consistency(config, args.run, load_relation(args.model_dir, args.device))
        elif args.command == "sheet":
            return _sheet(args)
        elif args.command == "label":
            return _label(args)
        else:
            return _analyze(config, args)
        return 0
    except RunnerError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
