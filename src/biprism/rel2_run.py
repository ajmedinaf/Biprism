"""PRE-REL-002: the design of PRE-REL-001 on TriviaQA.

    python -m biprism.rel2_run pilot --lab-root .            # 120 questions, before the freeze
    python -m biprism.rel2_run audit --lab-root . --sheet labelled.csv
    python -m biprism.rel2_run draw  --lab-root .            # refuses without the freeze manifest
    python -m biprism.rel2_run shard --lab-root . --index 0  # refuses without the freeze manifest

Generation, gates and the audit are those of ``rel1_run``. Only the data, the outcome rule and the
seeds are new. Question and answer texts stay in the laboratory: published files hold ids only, and a
group is a number, because its name would be an answer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from biprism.core.grading import contains, is_abstention, normalize
from biprism.nqopen import usable_ids
from biprism.rel1_run import (
    CAP_SECONDS,
    N_ITEMS,
    PILOT_ITEMS,
    SHARD_SIZE,
    answer_in_gold,
    audit,
    generate,
    load_records,
    pilot_gates,
    write_sheet,
)

DATASET_FILE = Path("dataset") / "TriviaQA" / "rc-nocontext-validation.parquet"
DATASET_REVISION = "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"  # mandarjoshi/trivia_qa
DATASET_SHA256 = "48a5005c0eb4f8a4ae5b9868644297fd5bf1e694aeb3dc9c8ab958cac0d5b201"
PILOT_SEED = 31417000
DRAW_SEED = 31417001
SAMPLE_SEED = 31417003
SHORT_ALIAS = 2  # an alias of one or two characters counts only as the whole answer
SHEET_ALIASES = 5
FREEZE = Path("docs") / "preregistration" / "PRE-REL-002-freeze.json"
IDS = Path("experiments") / "Splits" / "rel2-ids.json"
RUN_DIR = Path("experiments") / "Runs" / "rel2-qwen3-4b"
PILOT_DIR = Path("experiments") / "Runs" / "rel2-pilot"


def build_rows(table: list[dict]) -> dict[str, dict]:
    """One row per question whose answer is a Wikipedia entity, with a numeric group per entity."""
    kept = {}
    for item in table:
        answer = item["answer"]
        if answer["type"] != "WikipediaEntity" or item["question_id"] in kept:
            continue
        aliases = [answer["value"], *answer["aliases"]]
        aliases = [a for a in dict.fromkeys(aliases) if normalize(a)]
        if not normalize(answer["value"]):
            continue
        entity = answer["normalized_matched_wiki_entity_name"] or answer["normalized_value"]
        kept[item["question_id"]] = {
            "row_id": f"triviaqa-{item['question_id']}",
            "question": item["question"],
            "possible_answers": json.dumps(aliases, ensure_ascii=False),
            "source": item["question_source"],
            "entity": normalize(entity) or normalize(answer["value"]),
        }
    number = {e: i for i, e in enumerate(sorted({r["entity"] for r in kept.values()}))}
    for row in kept.values():
        row["group"] = f"g{number[row.pop('entity')]:04d}"
    rows = {r["row_id"]: r for r in kept.values()}
    unique = set(usable_ids(list(rows.values()))[0])
    return {i: r for i, r in rows.items() if i in unique}


def grade(row: dict, answer: str) -> bool:
    """A gold alias inside the answer, or the answer inside the main gold answer.

    Aliases are not used in the second way: "Madrid, Spain" would accept "Spain" for Madrid.
    """
    if is_abstention(answer):
        return False
    main, *others = json.loads(row["possible_answers"])
    text = normalize(answer)
    for alias in (main, *others):
        name = normalize(alias)
        if text == name or (len(name) > SHORT_ALIAS and contains(text, alias)):
            return True
    return answer_in_gold(answer, [main])


def table(lab_root: Path) -> dict[str, dict]:
    import pyarrow.parquet as pq

    path = lab_root / DATASET_FILE
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATASET_SHA256:
        raise SystemExit("the dataset is not the pinned one")
    columns = ["question", "question_id", "question_source", "answer"]
    return build_rows(pq.read_table(path, columns=columns).to_pylist())


def pilot_ids(rows: dict[str, dict]) -> list[str]:
    rng = np.random.default_rng(PILOT_SEED)
    return [str(i) for i in rng.choice(sorted(rows), size=PILOT_ITEMS, replace=False)]


def draw_ids(rows: dict[str, dict]) -> list[str]:
    """The main sample. It takes no question and no answer entity of the pilot."""
    seen = {rows[i]["group"] for i in pilot_ids(rows)}
    free = sorted(i for i, r in rows.items() if r["group"] not in seen)
    rng = np.random.default_rng(DRAW_SEED)
    return [str(i) for i in rng.choice(free, size=N_ITEMS, replace=False)]


def require_freeze(lab_root: Path) -> None:
    if not (lab_root / FREEZE).is_file():
        raise SystemExit(f"not frozen: {FREEZE.as_posix()} does not exist")


def _for_sheet(rows: dict[str, dict]) -> dict[str, dict]:
    """The main answer and a few aliases: the full lists hold up to hundreds of names."""
    short = {}
    for i, row in rows.items():
        names = json.loads(row["possible_answers"])[:SHEET_ALIASES]
        short[i] = {**row, "possible_answers": json.dumps(names)}
    return short


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pilot", "audit", "draw", "shard"))
    parser.add_argument("--lab-root", required=True, type=Path)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--index", type=int)
    args = parser.parse_args(argv)
    root = args.lab_root.resolve()
    if args.command == "audit":
        if args.sheet is None:
            parser.error("audit needs --sheet")
        print(json.dumps(audit(load_records(root / PILOT_DIR), args.sheet, PILOT_SEED), indent=2))
        return 0
    if args.command != "pilot":
        require_freeze(root)
    rows = table(root)
    if args.command == "pilot":
        folder = root / PILOT_DIR
        summary = generate(root, rows, pilot_ids(rows), 0, folder, grade, SAMPLE_SEED)
        records = load_records(folder)
        text = json.dumps({**pilot_gates(records, summary), "run": summary}, indent=2) + "\n"
        (folder / "gates.json").write_text(text, encoding="utf-8")
        write_sheet(records, _for_sheet(rows), folder / "sheet.csv", PILOT_SEED)
        print(text)
    elif args.command == "draw":
        path = root / IDS
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump({"seed": DRAW_SEED, "ids": draw_ids(rows)}, handle)
    else:
        ids = json.loads((root / IDS).read_text(encoding="utf-8"))["ids"]
        if args.index is None or not 0 <= args.index < N_ITEMS // SHARD_SIZE:
            parser.error("shard needs --index from 0 to 8")
        spent = sum(
            json.loads(p.read_text(encoding="utf-8"))["elapsed_s"]
            for p in (root / RUN_DIR).glob("shard-*/summary.json")
        )
        if spent > CAP_SECONDS:
            raise SystemExit("the time cap is spent")
        first = args.index * SHARD_SIZE
        target = root / RUN_DIR / f"shard-{args.index}"
        chosen = ids[first : first + SHARD_SIZE]
        print(json.dumps(generate(root, rows, chosen, first, target, grade, SAMPLE_SEED), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
