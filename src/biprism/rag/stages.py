"""The stages between a frozen question file and a table of signals and labels.

prepare (retrieval, CPU) -> generate (answering model) -> samples (same model) -> judge ->
consistency (entailment) -> label (blind sheet out, labels in). Each stage writes once, keeps
partial rows when it stops, and records the hashes of its inputs and outputs.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from biprism.core.behaviour_baselines import (
    self_consistency,
    semantic_entropy,
)
from biprism.rag import prompts
from biprism.rag.config import StudyConfig
from biprism.rag.nli import Relation, answer_equivalence
from biprism.rag.retrieval import BM25
from biprism.rag.store import Stage, check_stage, read_jsonl, sha256, write_jsonl
from biprism.rag.text_es import is_abstention_es
from biprism.runner.config import RunnerError

MAIN_SETS = ("TRAIN", "CAL", "TEST-A", "TEST-B")
RESERVE_SETS = ("RESERVE-A", "RESERVE-B")
PILOT_SETS = ("PILOT-A", "PILOT-B")
SAMPLED_SETS = ("PILOT-A", "PILOT-B", "CAL", "TEST-A", "TEST-B", *RESERVE_SETS)
VERDICTS = ("correct", "incorrect", "ambiguous")


class Clock:
    """Wall-clock cap, checked before every batch."""

    def __init__(self, cap_s: float, now: Callable[[], float] = time.monotonic) -> None:
        self.cap_s, self.now, self.start = cap_s, now, now()

    def check(self) -> None:
        if self.now() - self.start > self.cap_s:
            raise RunnerError("wall-clock cap exceeded")


def load_questions(config: StudyConfig) -> list[dict]:
    data = config["data"]
    rows = [
        row
        for name, digest in zip(data["questions"], data["sha256"], strict=True)
        for row in read_jsonl(config.folder / name, digest)
    ]
    if len({r["id"] for r in rows}) != len(rows):
        raise RunnerError("duplicate question ids")
    sets_by_group: dict[str, set[str]] = {}
    for r in rows:
        sets_by_group.setdefault(r["group"], set()).add(r["set"])
    crossed = [g for g, s in sets_by_group.items() if len(s) > 1]
    if crossed:
        raise RunnerError(f"{len(crossed)} groups appear in more than one set")
    return rows


def load_indexes(config: StudyConfig, work: Path) -> dict[str, list[dict]]:
    rag = config["rag"]
    return {
        name: read_jsonl(work / rag[f"index_{name.lower()}"], rag[f"index_{name.lower()}_sha256"])
        for name in ("A", "B")
    }


def prepare(config: StudyConfig, work: Path, out: Path, sets: Iterable[str]) -> Path:
    """Retrieve the passages of every question and build its prompt inputs."""
    questions = [q for q in load_questions(config) if q["set"] in set(sets)]
    if not questions:
        raise RunnerError("no questions in the requested sets")
    rag = config["rag"]
    stage = Stage(out / "contexts", "prepare", {"config": config.config_sha256})
    engines = {}
    for name, passages in load_indexes(config, work).items():
        engines[name] = BM25(passages, rag["k1"], rag["b"])
    rows = []
    for q in questions:
        engine = engines[q["corpus"]]
        if q["withheld"] and any(p["group"] == q["group"] for p in engine.passages):
            raise RunnerError(f"withheld source of {q['id']} is still in the index")
        found, signals = engine.search(q["question"], rag["top_k"])
        ids = [p["passage_id"] for p in found]
        stratum = "withheld" if q["withheld"] else "hit" if q["passage_id"] in ids else "miss"
        rows.append(
            {
                **{k: q[k] for k in ("id", "set", "corpus", "group", "question", "answer")},
                "stratum": stratum,
                "retrieved": ids,
                "passages": prompts.format_passages(found),
                "signals": signals,
            }
        )
    write_jsonl(stage.path("contexts.jsonl"), rows)
    return stage.close()


def batching(config: StudyConfig, out: Path, backend: Any, n: int = 40) -> dict[str, Any]:
    """Gate V3: the same prompts one by one and in batches must give the same text and states."""
    contexts, inputs = _contexts(out)
    size = config["generation"]["batch_size"]
    rows = contexts[:n]
    stage = Stage(out / "batching", "batching", {**inputs, "config": config.config_sha256})

    def body() -> dict[str, Any]:
        limit = config["generation"]["max_new_tokens"]
        one, many = {}, {}
        for r in rows:
            text = prompts.WITH_CONTEXT.format(**r)
            one[r["id"]] = backend.greedy([text], limit)[0]
        for batch in _batches(rows, size, lambda r: len(r["passages"])):
            texts = [prompts.WITH_CONTEXT.format(**r) for r in batch]
            for r, a in zip(batch, backend.greedy(texts, limit), strict=True):
                many[r["id"]] = a
        same = [one[i]["answer"] == many[i]["answer"] for i in one]
        # The repository's own scale (see ``smoke_batch``): max |a - b| over max |a|.
        shift = [
            float(np.abs(one[i]["state"] - many[i]["state"]).max() / np.abs(one[i]["state"]).max())
            for i in one
        ]
        result = {"n": len(rows), "same_text": float(np.mean(same)), "max_shift": max(shift)}
        result["median_shift"] = float(np.median(shift))
        result["passed"] = result["same_text"] >= 0.95 and result["max_shift"] <= 0.01
        write_jsonl(
            stage.path("pairs.jsonl"),
            [{"id": i, "one": one[i]["answer"], "batch": many[i]["answer"]} for i in one],
        )
        return {"result": result}

    _run(stage, body)
    return check_stage(out / "batching")["result"]


def _contexts(out: Path) -> tuple[list[dict], dict[str, str]]:
    check_stage(out / "contexts")
    path = out / "contexts" / "contexts.jsonl"
    return read_jsonl(path), {"contexts.jsonl": sha256(path)}


def _batches(rows: list[dict], size: int, length: Callable[[dict], int]) -> list[list[dict]]:
    """Rows of similar length together; the order is fixed by (length, id)."""
    ordered = sorted(rows, key=lambda r: (length(r), r["id"]))
    return [ordered[i : i + size] for i in range(0, len(ordered), size)]


def _run(stage: Stage, body: Callable[[], dict[str, Any]]) -> Path:
    try:
        extra = body()
    except BaseException as error:
        stage.close(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    return stage.close(**extra)


def generate(config: StudyConfig, out: Path, backend: Any, log: Callable[[str], None] = print):
    """Greedy answer with context, P(True), question-only state, and closed-book test answers."""
    contexts, inputs = _contexts(out)
    gen = config["generation"]
    white = "hidden_states" in backend.capabilities
    logprobs = "logprobs" in backend.capabilities
    stage = Stage(out / "answers", "generate", {**inputs, "config": config.config_sha256})
    clock = Clock(config["limits"]["wall_clock_s"])

    def body() -> dict[str, Any]:
        states, closed_states, ids, timing = [], [], [], {}
        batches = _batches(contexts, gen["batch_size"], lambda r: len(r["passages"]))
        started = time.monotonic()
        with stage.path("answers.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
            for n, batch in enumerate(batches):
                clock.check()
                texts = [prompts.WITH_CONTEXT.format(**r) for r in batch]
                results = backend.greedy(texts, gen["max_new_tokens"])
                ptrue: list[float | None] = [None] * len(batch)
                if logprobs:
                    asked = [
                        prompts.P_TRUE.format(**{**r, "answer": a["answer"]})
                        for r, a in zip(batch, results, strict=True)
                    ]
                    ptrue = backend.p_true(asked, prompts.YES, prompts.NO)
                if white:
                    closed = [prompts.CLOSED_BOOK.format(**r) for r in batch]
                    closed_states.extend(backend.states(closed))
                    states.extend(a["state"] for a in results)
                    ids.extend(r["id"] for r in batch)
                for r, a, p in zip(batch, results, ptrue, strict=True):
                    record = {
                        "id": r["id"],
                        "answer": a["answer"],
                        "abstained": not a["answer"] or is_abstention_es(a["answer"]),
                        "features": a["features"],
                        "p_true": p,
                        "n_prompt_tokens": a["n_prompt_tokens"],
                        "ended": a["ended"],
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                if n % 50 == 0:
                    log(f"generate {n}/{len(batches)} at {time.monotonic() - started:.0f} s")
        timing["with_context_s"] = round(time.monotonic() - started, 1)
        if white:
            with stage.path("states.npz").open("xb") as handle:
                np.savez(
                    handle,
                    ids=np.array(ids),
                    context=np.stack(states).astype(np.float32),
                    closed=np.stack(closed_states).astype(np.float32),
                )
        started = time.monotonic()
        rows = []
        tested = [r for r in contexts if r["set"].startswith(("TEST", "RESERVE", "PILOT"))]
        for batch in _batches(tested, gen["batch_size"], lambda r: len(r["question"])):
            clock.check()
            texts = [prompts.CLOSED_BOOK.format(**r) for r in batch]
            for r, a in zip(batch, backend.greedy(texts, gen["max_new_tokens"]), strict=True):
                abstained = not a["answer"] or is_abstention_es(a["answer"])
                rows.append({"id": r["id"], "answer": a["answer"], "abstained": abstained})
        write_jsonl(stage.path("closed-book.jsonl"), rows)
        timing["closed_book_s"] = round(time.monotonic() - started, 1)
        return {"timing": timing, "rows": len(contexts)}

    return _run(stage, body)


def sample(config: StudyConfig, out: Path, backend: Any, log: Callable[[str], None] = print):
    """``samples_k`` answers per question of the calibration and test sets."""
    contexts, inputs = _contexts(out)
    gen = config["generation"]
    order = {q["id"]: i for i, q in enumerate(load_questions(config))}
    rows = [r for r in contexts if r["set"] in SAMPLED_SETS]
    stage = Stage(out / "samples", "sample", {**inputs, "config": config.config_sha256})
    clock = Clock(config["limits"]["wall_clock_s"])

    def body() -> dict[str, Any]:
        started = time.monotonic()
        with stage.path("samples.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
            for n, r in enumerate(rows):
                clock.check()
                answers = backend.sample(
                    prompts.WITH_CONTEXT.format(**r),
                    gen["samples_k"],
                    gen["sample_seed"] + order[r["id"]],
                    gen["max_new_tokens"],
                    gen["temperature"],
                    gen["top_p"],
                )
                if len(answers) != gen["samples_k"]:
                    raise RunnerError(f"{r['id']}: expected {gen['samples_k']} samples")
                record = {"id": r["id"], "samples": answers}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                if n % 50 == 0:
                    log(f"sample {n}/{len(rows)} at {time.monotonic() - started:.0f} s")
        return {"rows": len(rows)}

    return _run(stage, body)


def judge(config: StudyConfig, out: Path, judge_fn: Callable[[list[dict]], list[dict]]) -> Path:
    """Verdicts of the judge on every emitted answer, with and without context."""
    contexts, inputs = _contexts(out)
    check_stage(out / "answers")
    source = {r["id"]: r for r in contexts}
    items = []
    for name, prefix in (("answers.jsonl", "ctx"), ("closed-book.jsonl", "closed")):
        path = out / "answers" / name
        inputs[name] = sha256(path)
        for a in read_jsonl(path):
            if not a["abstained"]:
                q = source[a["id"]]
                items.append(
                    {
                        "row_id": f"{prefix}:{a['id']}",
                        "question": q["question"],
                        "answer": a["answer"],
                        "correct": [q["answer"]],
                        "incorrect": [],
                    }
                )
    stage = Stage(out / "verdicts", "judge", inputs)

    def body() -> dict[str, Any]:
        verdicts = judge_fn(items)
        write_jsonl(stage.path("verdicts.jsonl"), verdicts)
        return {"rows": len(verdicts)}

    return _run(stage, body)


def consistency(config: StudyConfig, out: Path, relation: Relation) -> Path:
    """Self-consistency and semantic entropy of the samples."""
    check_stage(out / "samples")
    path = out / "samples" / "samples.jsonl"
    stage = Stage(out / "consistency", "consistency", {"samples.jsonl": sha256(path)})
    same = answer_equivalence(relation)

    def body() -> dict[str, Any]:
        rows = [
            {
                "id": r["id"],
                "self_consistency": self_consistency(r["samples"], same),
                "semantic_entropy": semantic_entropy(r["samples"], same),
            }
            for r in read_jsonl(path)
        ]
        write_jsonl(stage.path("consistency.jsonl"), rows)
        return {"rows": len(rows)}

    return _run(stage, body)


def label_sheet(out: Path, sets: Iterable[str], seed: int, limit: int | None = None) -> list[dict]:
    """Emitted answers in random order, with no score, verdict, stratum or set on the sheet."""
    contexts, _ = _contexts(out)
    check_stage(out / "answers")
    wanted = {r["id"]: r for r in contexts if r["set"] in set(sets)}
    answers = [
        a
        for a in read_jsonl(out / "answers" / "answers.jsonl")
        if a["id"] in wanted and not a["abstained"]
    ]
    answers.sort(key=lambda a: a["id"])
    random.Random(seed).shuffle(answers)
    return [
        {
            "row": i,
            "id": a["id"],
            "question": wanted[a["id"]]["question"],
            "reference": wanted[a["id"]]["answer"],
            "answer": a["answer"],
        }
        for i, a in enumerate(answers[:limit])
    ]


def import_labels(out: Path, name: str, sheet: list[dict], labels: dict[str, str], source: str):
    """Store labels for one sheet. Every row needs a label and no other row may have one."""
    ids = {r["id"] for r in sheet}
    if set(labels) != ids:
        raise RunnerError(f"labels must cover the sheet exactly ({len(set(labels) ^ ids)} differ)")
    bad = sorted({v for v in labels.values()} - set(VERDICTS))
    if bad:
        raise RunnerError(f"unknown labels: {bad}")
    stage = Stage(out / name, "label", {"answers.jsonl": sha256(out / "answers/answers.jsonl")})
    write_jsonl(
        stage.path("labels.jsonl"),
        [{"id": i, "label": labels[i], "source": source} for i in sorted(labels)],
    )
    return stage.close(rows=len(labels), source=source)
