"""Seeded draws: groups to sets, passages to authoring slots, and withheld groups.

The order matters. Sets are drawn before authoring and are not shown on the authoring sheet.
Withheld groups are drawn after the question file is closed, so wording cannot depend on them.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict

DRAW_SEED = 20270101
WITHHOLD_SEED = 20270102
SPARE = 1.10
# Test quotas per norm (corpus A). Joined norms share one quota.
QUOTAS = (
    (("BOE-A-2022-7191",), 40),
    (("BOE-A-2017-12902",), 40),
    (("BOE-A-2015-10565",), 25),
    (("BOE-A-2015-10566",), 25),
    (("BOE-A-2018-16673",), 25),
    (("BOE-A-2021-5032",), 15),
    (("BOE-A-2010-1331",), 10),
    (("BOE-A-2018-12257", "BOE-A-2021-1192"), 10),
    (("BOE-A-2011-7630", "BOE-A-2011-8849"), 10),
)
SIZES = {
    "TEST-A": 200,
    "TEST-B": 200,
    "RESERVE-A": 200,
    "RESERVE-B": 200,
    "CAL": 200,
    "PILOT-A": 40,
    "PILOT-B": 20,
    "TRAIN": 1500,
}


def sentences(text: str, low: int = 12, high: int = 42) -> list[str]:
    """Sentences usable as an authoring excerpt; every one is a literal span of ``text``."""
    parts = [s.strip() for p in text.split("\n") for s in re.split(r"(?<=[.;:])\s+", p)]
    return [s for s in parts if low <= len(s.split()) <= high]


def _take(rng, passages, target, per_group, used):
    """Whole groups at random until ``target`` slots are filled."""
    by_group = defaultdict(list)
    for p in passages:
        if p["group"] not in used and sentences(p["text"]):
            by_group[p["group"]].append(p)
    order = sorted(by_group)
    rng.shuffle(order)
    out = []
    for group in order:
        if len(out) >= target:
            break
        rows = by_group[group]
        rng.shuffle(rows)
        used.add(group)
        out += rows[: min(per_group, target - len(out))]
    return out


def draw_slots(corpora: dict[str, list[dict]], seed: int = DRAW_SEED) -> list[dict]:
    """Authoring slots with a hidden set name, in random order. Groups never cross sets."""
    rng = random.Random(seed)
    used: set[str] = set()
    slots = []

    def add(name, rows):
        for i, p in enumerate(rows):
            excerpt = rng.choice(sentences(p["text"]))
            slots.append({"set": name, "rank": i, "passage": p, "excerpt": excerpt})

    for name in ("TEST-A", "RESERVE-A"):
        for norms, quota in QUOTAS:
            pool = [p for p in corpora["A"] if p["source"] in norms]
            add(f"{name}|{norms[0]}", _take(rng, pool, round(quota * SPARE + 0.5), 2, used))
    for name in ("TEST-B", "RESERVE-B"):
        add(name, _take(rng, corpora["B"], round(SIZES[name] * SPARE), 2, used))
    add("PILOT-B", _take(rng, corpora["B"], 22, 2, used))
    add("PILOT-A", _take(rng, corpora["A"], 44, 1, used))
    add("CAL", _take(rng, corpora["A"], 215, 2, used))
    add("TRAIN", _take(rng, corpora["A"], 1570, 10**6, used))
    rng.shuffle(slots)
    for i, slot in enumerate(slots):
        slot["slot"] = i
    return slots


def withhold(rows: list[dict], share: float = 0.25, seed: int = WITHHOLD_SEED) -> set[str]:
    """Groups removed from the index: exactly ``share`` of the questions of every set."""
    rng = random.Random(seed)
    out: set[str] = set()
    for name in sorted({r["set"] for r in rows}):
        count: dict[str, int] = defaultdict(int)
        for r in rows:
            if r["set"] == name:
                count[r["group"]] += 1
        target = round(share * sum(count.values()))
        order = sorted(count)
        rng.shuffle(order)
        got = 0
        for group in order:
            if got + count[group] <= target:
                out.add(group)
                got += count[group]
        if got != target:
            raise ValueError(f"cannot withhold exactly {target} questions in {name}: got {got}")
    return out
