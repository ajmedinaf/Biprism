"""PRE-REL-001 (closed at the pilot) and the generation code that PRE-REL-002 reuses.

    python -m biprism.rel1_run pilot --lab-root . --round 3  # 120 used questions, before the freeze
    python -m biprism.rel1_run audit --lab-root . --round 3 --sheet labelled.csv
    python -m biprism.rel1_run draw  --lab-root .            # refuses without the freeze manifest
    python -m biprism.rel1_run shard --lab-root . --index 0  # refuses without the freeze manifest

One batch gives the greedy answer, its output features, 5 samples, P(True), and the layer-18 state at
the last prompt token and at the last answer token. Outputs are written once. torch is imported inside
the functions that need it.
"""

from __future__ import annotations

import argparse
import copy
import csv
import ctypes
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from biprism.core.behaviour_baselines import (
    cluster_answers,
    normalized_equivalence,
    self_consistency,
    semantic_entropy,
)
from biprism.core.grading import contains, grade_popqa, is_abstention, normalize
from biprism.core.ptrue import build_prompt
from biprism.core.rivals import lookup_rival
from biprism.mis7_second_model import DATASET_FILE, DATASET_SHA256, load_qwen, repo_ids

PROMPT = "Answer with only the answer, in as few words as possible.\n\n{question}"
MAX_NEW_TOKENS = 24
SAMPLES = 5
TEMPERATURE = 0.7
TOP_P = 0.95
BATCH_SIZE = 24
N_ITEMS = 4320
SHARD_SIZE = 480
CAP_SECONDS = 21_600
PILOT_ITEMS = 120
PILOT_MAX_HOURS = 5  # 4 until the pilot; raised by the author before the freeze
PILOT_SEEDS = {1: 31416000, 2: 31416007, 3: 31416008}
DRAW_SEED = 31416001
SAMPLE_SEED = 31416003
FEATURES = (
    "n_answer_tokens",
    "mean_logprob",
    "min_logprob",
    "mean_entropy",
    "mean_margin",
    "first_token_logprob",
)
QUESTION_TYPES = ("how many", "who", "when", "where")  # the first that appears is the type
SCOPE = ("who",)  # the study; round 2 used the four types
# Words that never make a partial answer correct on their own.
WEAK_WORDS = frozenset(
    """about after also around before between during from into over since than that their them then
    there these they this those until were what when where which while with within
    january february march april june july august september october november december
    monday tuesday wednesday thursday friday saturday sunday
    zero three four five seven eight nine eleven twelve twenty thirty forty fifty hundred thousand
    million billion dozen first second third fourth fifth
    year years month months week weeks days hour hours minute minutes season century early late
    north south east west northern southern eastern western city state county country area region
    king queen president lord lady saint""".split()
)
FREEZE = Path("docs") / "preregistration" / "PRE-REL-001-freeze.json"
IDS = Path("experiments") / "Splits" / "rel1-ids.json"
PREVIOUS_IDS = Path("experiments") / "Splits" / "mis7-ids.json"
RUN_DIR = Path("experiments") / "Runs" / "rel1-qwen3-4b"
PILOT_DIRS = {
    1: Path("experiments") / "Runs" / "rel1-pilot",
    2: Path("experiments") / "Runs" / "rel1-pilot-2",
    3: Path("experiments") / "Runs" / "rel1-pilot-3",
}


def answer_in_gold(answer: str, aliases: list[str]) -> bool:
    """True when the whole answer is a whole-word part of a gold alias and says something.

    It needs a year (1000 to 2099) or a word of four letters or more that is not in ``WEAK_WORDS``. So
    an article, a loose digit, a month or a unit is never enough.
    """
    norm = normalize(answer)
    words = norm.split()
    strong = any(
        re.fullmatch(r"1\d{3}|20\d{2}", w) or (len(w) >= 4 and w.isalpha() and w not in WEAK_WORDS)
        for w in words
    )
    return strong and any(contains(normalize(a), answer) for a in aliases)


def is_correct(question: str, answer: str, aliases: list[str]) -> bool:
    """The outcome rule: a gold alias in the answer, or the answer in a gold alias.

    The second way is closed to "how many" questions: part of a quantity is another quantity.
    """
    if is_abstention(answer):
        return False
    if grade_popqa(answer, aliases) == "correct":
        return True
    return question_type(question) != "how many" and answer_in_gold(answer, aliases)


def question_type(question: str) -> str:
    text = f" {question.lower()} "
    for kind in QUESTION_TYPES:
        if f" {kind} " in text:
            return kind
    return "other"


def _prefill(model, prompts: list[list[int]], pad_id: int, use_cache: bool):
    import torch

    width = max(len(p) for p in prompts)
    device = next(model.parameters()).device
    ids = torch.tensor([[pad_id] * (width - len(p)) + p for p in prompts], device=device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
    out = model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
        use_cache=use_cache,
        logits_to_keep=1,
    )
    return out, mask


def _step(model, token, mask, cache):
    import torch

    mask = torch.cat([mask, mask.new_ones((mask.shape[0], 1))], dim=1)
    out = model(
        input_ids=token[:, None],
        attention_mask=mask,
        position_ids=mask.sum(-1, keepdim=True) - 1,
        past_key_values=cache,
        use_cache=True,
    )
    return out, mask


def greedy(model, out, mask, last, eos: set[int], max_new: int) -> list[dict]:
    """Greedy answers with output features and the state at the last answer token.

    ``last`` returns the block output of the latest forward pass at its final position. The end token
    is not part of the answer or of its features. An empty answer keeps the features of the end token,
    with length 0, and has no answer state.
    """
    n = mask.shape[0]
    rows = [{"tokens": [], "ended": False, "stats": [], "state": None} for _ in range(n)]
    for step in range(max_new):
        logp = out.logits[:, -1].float().log_softmax(-1)
        token = logp.argmax(-1)
        top = logp.topk(2).values
        entropy = -(logp.exp() * logp).sum(-1)
        stats = zip(
            top[:, 0].tolist(), entropy.tolist(), (top[:, 0] - top[:, 1]).tolist(), strict=True
        )
        fed = []
        for i, (t, values) in enumerate(zip(token.tolist(), stats, strict=True)):
            row = rows[i]
            if row["ended"]:
                continue
            if t in eos:
                row["ended"] = True
                if step == 0:
                    row["stats"].append(values)
            else:
                row["tokens"].append(t)
                row["stats"].append(values)
                fed.append(i)
        if not fed:
            break
        out, mask = _step(model, token, mask, out.past_key_values)
        states = last()
        for i in fed:
            rows[i]["state"] = states[i]
    for row in rows:
        lp, ent, margin = (np.array(v) for v in zip(*row.pop("stats"), strict=True))
        row["features"] = {
            "n_answer_tokens": float(len(row["tokens"])),
            "mean_logprob": float(lp.mean()),
            "min_logprob": float(lp.min()),
            "mean_entropy": float(ent.mean()),
            "mean_margin": float(margin.mean()),
            "first_token_logprob": float(lp[0]),
        }
    return rows


def nucleus(logits, uniform, temperature: float = TEMPERATURE, top_p: float = TOP_P):
    """One token per row by inverse transform on the nucleus. ``uniform`` holds numbers in [0, 1)."""
    p = (logits.float() / temperature).softmax(-1)
    k = min(1024, p.shape[-1])
    values, index = p.topk(k)
    if bool((values.sum(-1) < top_p).any()):  # rare: a very flat distribution
        values, index = p.sort(descending=True)
    before = values.cumsum(-1) - values
    values = values * (before < top_p)
    cumulative = values.cumsum(-1)
    target = uniform[:, None].to(cumulative) * cumulative[:, -1:]
    choice = (cumulative <= target).sum(-1, keepdim=True).clamp(max=values.shape[-1] - 1)
    return index.gather(-1, choice)[:, 0]


def sample(model, logits, cache, mask, seeds: list[int], eos: set[int], max_new: int):
    """``SAMPLES`` answers per row, from a private copy of the prefill cache."""
    import torch

    cache.batch_repeat_interleave(SAMPLES)
    mask = mask.repeat_interleave(SAMPLES, dim=0)
    logits = logits.repeat_interleave(SAMPLES, dim=0)
    draws = np.stack([np.random.default_rng(s).random((SAMPLES, max_new)) for s in seeds])
    draws = torch.from_numpy(draws.reshape(-1, max_new))
    new: list[list[int]] = [[] for _ in range(mask.shape[0])]
    ended = [False] * len(new)
    for step in range(max_new):
        token = nucleus(logits, draws[:, step])
        for i, t in enumerate(token.tolist()):
            ended[i] = ended[i] or t in eos
            if not ended[i]:
                new[i].append(t)
        if all(ended) or step + 1 == max_new:
            break
        out, mask = _step(model, token, mask, cache)
        logits = out.logits[:, -1]
    return [new[k : k + SAMPLES] for k in range(0, len(new), SAMPLES)]


def nq_grade(row: dict, answer: str) -> bool:
    return is_correct(row["question"], answer, json.loads(row["possible_answers"]))


def answer_batch(
    loaded, batch: list[tuple[int, dict]], grade=nq_grade, sample_seed: int = SAMPLE_SEED
) -> tuple[list[dict], np.ndarray, dict]:
    """Records, states ``[rows, 2, dim]`` (question, answer) and seconds per phase."""
    import torch

    tokenizer, model, module, eos, encode = loaded
    pad = tokenizer.pad_token_id
    seen: list = []

    def hook(_module, _inputs, output) -> None:
        seen[:] = [output[0] if isinstance(output, tuple) else output]

    def last() -> np.ndarray:
        return seen[0][:, -1].float().cpu().numpy().astype(np.float32)

    clock, seconds = time.monotonic(), {}

    def lap(name: str) -> None:
        nonlocal clock
        now = time.monotonic()
        seconds[name], clock = now - clock, now

    handle = module.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            prompts = [encode(PROMPT.format(question=row["question"])) for _, row in batch]
            out, mask = _prefill(model, prompts, pad, use_cache=True)
            question_state = last()
            first_logits = out.logits[:, -1].clone()
            private = copy.deepcopy(out.past_key_values)
            lap("prompt")
            rows = greedy(model, out, mask, last, eos, MAX_NEW_TOKENS)
            del out  # its cache is no longer needed, and memory is short
            lap("greedy")
            seeds = [sample_seed + index for index, _ in batch]
            samples = sample(model, first_logits, private, mask, seeds, eos, MAX_NEW_TOKENS)
            del private, first_logits
            lap("samples")
            texts = [tokenizer.decode(r["tokens"], skip_special_tokens=True).strip() for r in rows]
            checks = [
                encode(build_prompt(row["question"], text))
                for (_, row), text in zip(batch, texts, strict=True)
            ]
            verdict = _prefill(model, checks, pad, use_cache=False)[0].logits[:, -1].float()
            yes, no = (
                tokenizer(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "No")
            )
            ptrue = (verdict[:, yes] - verdict[:, no]).tolist()
            lap("ptrue")
    finally:
        handle.remove()
    records, states = [], []
    for i, (index, row) in enumerate(batch):
        drawn = [tokenizer.decode(t, skip_special_tokens=True).strip() for t in samples[i]]
        clusters = cluster_answers(drawn, normalized_equivalence)
        gold = json.loads(row["possible_answers"])
        answer_state = rows[i]["state"]
        empty = answer_state is None
        states.append(np.stack([question_state[i], question_state[i] if empty else answer_state]))
        records.append(
            {
                "index": index,
                "row_id": row["row_id"],
                "group": row["group"],
                "answer": texts[i],
                "samples": drawn,
                "features": rows[i]["features"],
                "ptrue_logit": ptrue[i],
                "self_consistency": self_consistency(drawn),
                "semantic_entropy": semantic_entropy(drawn),
                "sample_clusters": len(clusters.sizes),
                "question_tokens": len(
                    tokenizer(row["question"], add_special_tokens=False)["input_ids"]
                ),
                "question_type": question_type(row["question"]),
                "n_gold": len(gold),
                "source": row.get("source"),
                "empty": empty,
                "truncated": not rows[i]["ended"],
                "abstained": is_abstention(texts[i]),
                "correct": bool(grade(row, texts[i])),
            }
        )
    stacked = np.stack(states)
    if not np.isfinite(stacked).all() or not np.isfinite(ptrue).all():
        raise ValueError("non-finite state or score")
    return records, stacked, seconds


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _table(lab_root: Path) -> dict[str, dict]:
    from biprism.data import load_rows

    path = lab_root / DATASET_FILE
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATASET_SHA256:
        raise SystemExit("the dataset is not the pinned one")
    return {r["row_id"]: r for r in load_rows("nqopen", path)}


def _usable(rows: dict[str, dict]) -> set[str]:
    from biprism.nqopen import usable_ids

    return set(usable_ids(list(rows.values()))[0])


def pilot_ids(lab_root: Path, rows: dict[str, dict], number: int) -> list[str]:
    """Questions that earlier studies already used, so the main draw loses nothing.

    Round 1 took every question type, round 2 the four types, and round 3 the scope of the study.
    No round repeats a question of an earlier one.
    """
    used = repo_ids(lab_root / "docs") & _usable(rows)
    if number > 1:
        used = _in_scope(used, rows, QUESTION_TYPES if number == 2 else SCOPE)
    for earlier in range(1, number):
        used -= set(pilot_ids(lab_root, rows, earlier))
    rng = np.random.default_rng(PILOT_SEEDS[number])
    return [str(i) for i in rng.choice(sorted(used), size=PILOT_ITEMS, replace=False)]


def _in_scope(ids: set[str], rows: dict[str, dict], types: tuple[str, ...] = SCOPE) -> set[str]:
    return {i for i in ids if question_type(rows[i]["question"]) in types}


def draw_ids(lab_root: Path, rows: dict[str, dict]) -> list[str]:
    previous = json.loads((lab_root / PREVIOUS_IDS).read_text(encoding="utf-8"))["ids"]
    out = repo_ids(lab_root / "docs") | set(previous)
    for number in PILOT_SEEDS:
        out |= set(pilot_ids(lab_root, rows, number))
    free = sorted(_in_scope(_usable(rows) - out, rows))
    rng = np.random.default_rng(DRAW_SEED)
    return [str(i) for i in rng.choice(free, size=N_ITEMS, replace=False)]


def require_freeze(lab_root: Path) -> None:
    if not (lab_root / FREEZE).is_file():
        raise SystemExit(f"not frozen: {FREEZE.as_posix()} does not exist")


def return_freed_memory() -> None:
    """Ask glibc to give freed blocks of 1 MB or more back to the system at once.

    The caches grow by one token per step, so each step frees large blocks. Kept in the heap, they
    pushed the memory-mapped weights out of memory, and the run read them from disk again and again.
    """
    if sys.platform == "linux":
        libc = ctypes.CDLL(None)
        libc.mallopt(-3, 1 << 20)  # M_MMAP_THRESHOLD, which also stops its automatic growth
        libc.mallopt(-1, 1 << 20)  # M_TRIM_THRESHOLD


def peak_memory_gb() -> float | None:
    """Peak of private memory plus resident weights, in GB. Linux only."""
    try:
        import resource
    except ImportError:
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2)


def generate(
    lab_root: Path,
    rows: dict,
    ids: list[str],
    offset: int,
    target: Path,
    grade=nq_grade,
    sample_seed: int = SAMPLE_SEED,
) -> dict:
    """Answer ``ids`` into ``target``. The folder gets its final name only when complete."""
    import torch
    import transformers

    if target.exists():
        raise SystemExit(f"{target} exists; finished runs are never repeated")
    partial = target.with_name(target.name + ".partial")
    interruptions = len(list(target.parent.glob(target.name + ".interrupted-*")))
    if partial.exists():
        interruptions += 1
        partial.rename(target.with_name(f"{target.name}.interrupted-{interruptions}"))
    partial.mkdir(parents=True)
    return_freed_memory()
    started, clock = _now(), time.monotonic()
    loaded = load_qwen(lab_root, "cpu")
    load_seconds = time.monotonic() - clock
    records, states, phases = [], [], {}
    for first in range(0, len(ids), BATCH_SIZE):
        chunk = [
            (offset + first + k, rows[rid]) for k, rid in enumerate(ids[first : first + BATCH_SIZE])
        ]
        new, block, seconds = answer_batch(loaded, chunk, grade, sample_seed)
        records += new
        states.append(block)
        for name, value in seconds.items():
            phases[name] = phases.get(name, 0.0) + value
        elapsed = time.monotonic() - clock
        print(f"{len(records)}/{len(ids)} {elapsed:.0f} s {peak_memory_gb()} GB", flush=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    (partial / "answers.jsonl").write_text(body, encoding="utf-8", newline="\n")
    np.save(partial / "states.npy", np.concatenate(states))
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=lab_root, capture_output=True, text=True, check=False
    )
    summary = {
        "started": started,
        "finished": _now(),
        "commit": commit.stdout.strip(),
        "items": len(records),
        "load_s": round(load_seconds, 1),
        "elapsed_s": round(time.monotonic() - clock, 1),
        "phase_s": {k: round(v, 1) for k, v in phases.items()},
        "interruptions": interruptions,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peak_memory_gb": peak_memory_gb(),
        "threads": torch.get_num_threads(),
        "answers_sha256": hashlib.sha256(body.encode()).hexdigest(),
        "states_sha256": hashlib.sha256((partial / "states.npy").read_bytes()).hexdigest(),
    }
    (partial / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    partial.rename(target)
    return summary


def load_records(folder: Path) -> list[dict]:
    lines = (folder / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def pilot_gates(records: list[dict], summary: dict) -> dict:
    """P1, P3 and P4. The share of correct answers stays out: the labeller must not see it."""
    per_item = (summary["elapsed_s"] - summary["load_s"]) / summary["items"]
    shards = N_ITEMS / SHARD_SIZE
    hours = (per_item * N_ITEMS + shards * summary["load_s"]) / 3600
    y = [r["correct"] for r in records]
    facts = {
        "type": [r["question_type"] for r in records],
        "clusters": [r["sample_clusters"] for r in records],
        "type_clusters": [(r["question_type"], r["sample_clusters"]) for r in records],
        "abstained_empty": [(r["abstained"], r["empty"]) for r in records],
    }
    best = max(lookup_rival(f[::2], y[::2], f[1::2], y[1::2])["accuracy"] for f in facts.values())
    truncated = float(np.mean([r["truncated"] for r in records]))
    return {
        "P1_hours_projected": round(hours, 2),
        "P1_pass": hours <= PILOT_MAX_HOURS,
        "P3_pass": best <= 0.98,
        "P4_pass": 0.10 <= float(np.mean(y)) <= 0.90,
        "truncated_share": round(truncated, 3),
        "seconds_per_question": round(per_item, 2),
    }


SHEET_COLUMNS = ("fila", "pregunta", "referencia", "respuesta", "etiqueta", "nota")


def write_sheet(records: list[dict], rows: dict[str, dict], path: Path, seed: int) -> None:
    """Blank sheet in random order, with nothing that reveals the rule's decision."""
    order = np.random.default_rng(seed).permutation(len(records))
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(SHEET_COLUMNS)
        for n, i in enumerate(order, start=1):
            row = rows[records[i]["row_id"]]
            gold = " | ".join(json.loads(row["possible_answers"]))
            out.writerow([n, row["question"], gold, records[i]["answer"], "", ""])


def audit(records: list[dict], sheet: Path, seed: int) -> dict:
    """Gate P2: the rule against the author's labels (c, i or a), with errors by class."""
    order = np.random.default_rng(seed).permutation(len(records))
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        labels = {int(r["fila"]): r["etiqueta"].strip().lower() for r in csv.DictReader(handle)}
    if set(labels) != set(range(1, len(records) + 1)) or set(labels.values()) - {"c", "i", "a"}:
        raise SystemExit("every row needs the label c, i or a")
    rule = np.array([records[i]["correct"] for i in order])
    person = np.array([labels[n] for n in range(1, len(records) + 1)])
    decided = person != "a"
    a, b = person[decided] == "c", rule[decided]
    agreement = float((a == b).mean())
    chance = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    kappa = (agreement - chance) / (1 - chance) if chance < 1 else 0.0
    return {
        "decided": int(decided.sum()),
        "ambiguous": int((~decided).sum()),
        "agreement": agreement,
        "kappa": kappa,
        "rule_wrong_on_correct": [int((a & ~b).sum()), int(a.sum())],
        "rule_wrong_on_incorrect": [int((~a & b).sum()), int((~a).sum())],
        "P2_pass": agreement >= 0.85 and kappa >= 0.60,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pilot", "audit", "draw", "shard"))
    parser.add_argument("--lab-root", required=True, type=Path)
    parser.add_argument("--round", type=int, choices=tuple(PILOT_SEEDS), default=3)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--index", type=int)
    args = parser.parse_args(argv)
    root = args.lab_root.resolve()
    if args.command == "audit":
        if args.sheet is None:
            parser.error("audit needs --sheet")
        records = load_records(root / PILOT_DIRS[args.round])
        print(json.dumps(audit(records, args.sheet, PILOT_SEEDS[args.round]), indent=2))
        return 0
    if args.command != "pilot":
        require_freeze(root)
    rows = _table(root)
    if args.command == "pilot":
        if args.round != max(PILOT_SEEDS):
            raise SystemExit("earlier rounds are closed: their question types were replaced")
        folder = root / PILOT_DIRS[args.round]
        summary = generate(root, rows, pilot_ids(root, rows, args.round), 0, folder)
        records = load_records(folder)
        gates = pilot_gates(records, summary)
        text = json.dumps({**gates, "run": summary}, indent=2) + "\n"
        (folder / "gates.json").write_text(text, encoding="utf-8")
        write_sheet(records, rows, folder / "sheet.csv", PILOT_SEEDS[args.round])
        print(text)
    elif args.command == "draw":
        path = root / IDS
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump({"seed": DRAW_SEED, "ids": draw_ids(root, rows)}, handle)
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
        summary = generate(root, rows, ids[first : first + SHARD_SIZE], first, target)
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
