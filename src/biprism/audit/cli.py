"""``biprism audit``: collect, sheet, fit and score."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from biprism.audit import core, report
from biprism.audit.collect import collect, load_questions
from biprism.rag.store import sha256, write_jsonl
from biprism.runner.config import RunnerError

SEED = 42


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="biprism audit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("collect", help="ask the assistant and record black-box signals")
    p.add_argument("--questions", required=True, type=Path, help="JSONL with id and prompt")
    p.add_argument("--endpoint", required=True, help="OpenAI-compatible base URL")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--logprobs", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--p-true",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="ask the model whether its answer is correct (needs log-probabilities)",
    )
    p.add_argument("--nli-dir", type=Path, help="local entailment model that compares samples")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=SEED)
    p = sub.add_parser("sheet", help="CSV to label the answers by hand")
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=SEED)
    p = sub.add_parser("fit", help="calibrate, evaluate on unseen answers and write the report")
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--labels", type=Path, help="the filled CSV, when labels are not in the records")
    p.add_argument("--out", required=True, type=Path, help="new folder")
    p.add_argument("--target", type=float, default=0.90)
    p.add_argument("--eval-share", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=SEED)
    p = sub.add_parser("score", help="apply a policy to new records")
    p.add_argument("--policy", required=True, type=Path)
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    return parser


def _collect(args: argparse.Namespace) -> None:
    from biprism.rag.text_es import equivalent_es
    from biprism.runner.endpoint import EndpointGenerator

    questions = load_questions(args.questions)
    same = equivalent_es
    if args.nli_dir:
        from biprism.rag.nli import answer_equivalence, load_relation

        same = answer_equivalence(load_relation(args.nli_dir, args.device))
    backend = EndpointGenerator(args.endpoint, args.model, logprobs=args.logprobs)
    try:
        handle = args.out.open("x", encoding="utf-8", newline="\n")
    except FileExistsError as error:
        raise RunnerError(f"{args.out} exists; it is not replaced") from error

    def save(record: dict) -> None:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()

    try:
        with handle:
            collect(
                questions,
                backend,
                args.samples,
                args.max_new_tokens,
                args.seed,
                same,
                log=print,
                save=save,
                p_true=args.p_true,
            )
    except RunnerError as error:
        if not args.out.stat().st_size:
            args.out.unlink()
            raise
        raise RunnerError(f"{error}. The records collected so far are in {args.out}") from error


def _fit(args: argparse.Namespace) -> None:
    rows = core.load_records(args.records)
    if args.labels:
        core.merge_labels(rows, core.read_sheet(args.labels))
    result = core.fit(rows, args.target, args.eval_share, args.seed)
    policy = {**result.pop("policy"), "records_sha256": sha256(args.records)}
    try:
        args.out.mkdir(parents=True)
    except FileExistsError as error:
        raise RunnerError(f"{args.out} exists; it is not replaced") from error
    for name, text in (
        ("policy.json", json.dumps(policy, indent=2, ensure_ascii=False) + "\n"),
        ("result.json", json.dumps(result, indent=2, ensure_ascii=False) + "\n"),
        ("report.md", report.markdown(result)),
        ("report.html", report.page(result)),
    ):
        (args.out / name).write_text(text, encoding="utf-8", newline="\n")
    e = result["evaluation"]
    print(f"{result['status']}: accepts {e['accepted']} of {result['counts']['evaluation']}")


def _score(args: argparse.Namespace) -> None:
    try:
        policy = core.check_policy(json.loads(args.policy.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as error:
        raise RunnerError(f"cannot read the policy: {type(error).__name__}") from error
    decisions = core.apply(policy, core.load_records(args.records))
    write_jsonl(args.out, decisions)
    counts = {d: sum(r["decision"] == d for r in decisions) for d in core.DECISIONS}
    print(json.dumps(counts))


def main(argv: list[str]) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "collect":
            _collect(args)
        elif args.command == "sheet":
            count = core.write_sheet(core.load_records(args.records), args.out, args.seed)
            print(f"{count} rows")
        elif args.command == "fit":
            _fit(args)
        else:
            _score(args)
        return 0
    except RunnerError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
