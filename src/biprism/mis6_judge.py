"""PRE-MIS-006 judging step (J1: Phi-3.5-mini-instruct, judge-1 prompt unchanged). NOT RUN.

Judge items follow ``run_gen_study._judge_items``: reference correct answers are the dataset's
``possible_answers``, and there are no reference incorrect answers for NQ-Open. The verdict is
``correct``, ``incorrect`` or ``ambiguous``. The ambiguous share must be at most 0.10 (PRE-MIS-006 section 5).
The judge gate (V-J) is reused from PRE-GEN-001; the prompt check is recorded in the freeze manifest.
"""

from __future__ import annotations

import json
from pathlib import Path

from biprism.judge import build_prompt, parse_verdict  # noqa: F401  (re-exported for the tests)

AMBIGUOUS_MAX = 0.10
GREEDY_KIND = "greedy"


def judge_items(greedy_records: list[dict], rows: dict[str, dict]) -> list[dict]:
    """One judge item per greedy answer, in record order."""
    items = []
    for rec in greedy_records:
        if rec["kind"] != GREEDY_KIND:
            continue
        row = rows[rec["row_id"]]
        items.append(
            {
                "row_id": rec["row_id"],
                "question": row["question"],
                "answer": rec["answer"],
                "correct": json.loads(row["possible_answers"]),
                "incorrect": [],
            }
        )
    return items


def ambiguous_share(verdicts: list[dict]) -> float:
    if not verdicts:
        raise ValueError("no verdicts")
    return sum(1 for v in verdicts if v["verdict"] == "ambiguous") / len(verdicts)


def judge_gate_passes(verdicts: list[dict]) -> bool:
    """Ambiguous share at most AMBIGUOUS_MAX (PRE-MIS-006 section 5)."""
    return ambiguous_share(verdicts) <= AMBIGUOUS_MAX


def run_judge(lab_root: Path, judge_dir: Path, run_dir_rel: Path) -> list[dict]:
    """Lab-only: judge every greedy answer of a completed run with J1 and write verdicts once.

    Requires the run summary to read ``completed``. Not run here.
    """
    from biprism.data import load_rows
    from biprism.judge import judge_all
    from biprism.modelio import eos_ids, load_model, make_encoder

    run_dir = lab_root / run_dir_rel
    summary = json.loads((run_dir / "run-summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed":
        raise SystemExit(f"run status is {summary['status']!r}; judging refused")
    out = run_dir / "verdicts-J1.jsonl"
    if out.exists():
        raise SystemExit("verdicts already exist; write-once")
    greedy = [
        json.loads(line)
        for line in (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rows = {
        r["row_id"]: r
        for r in load_rows("nqopen", lab_root / "dataset" / "NQ-Open" / "nq_open_all_v2.tsv")
    }
    items = judge_items(greedy, rows)
    tokenizer, model = load_model(
        str(judge_dir), "microsoft/Phi-3.5-mini-instruct", dtype="bfloat16", device="cuda"
    )
    encode = make_encoder(tokenizer, "cuda")
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)  # noqa: E731
    verdicts = judge_all(model, encode, decode, items, eos_ids(model))
    with out.open("x", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in verdicts))
    return verdicts


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="PRE-MIS-006 J1 judging (lab only; writes verdicts once)"
    )
    parser.add_argument("--lab-root", required=True, type=Path)
    parser.add_argument(
        "--judge-dir", required=True, type=Path, help="models/Phi-3.5-mini-instruct"
    )
    parser.add_argument("--run-dir", type=Path, default=Path("experiments/Runs/mis6-line1"))
    args = parser.parse_args(argv)
    verdicts = run_judge(args.lab_root, args.judge_dir, args.run_dir)
    print(f"judged {len(verdicts)} greedy answers; ambiguous share {ambiguous_share(verdicts):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
