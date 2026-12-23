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
SPARE = 1.20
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


_VERB = re.compile(
    r"\b(?:es|son|será|serán|deberá|deberán|podrá|podrán|corresponde\w*|permite\w*|utiliza\w*|"
    r"tendrá\w*|consiste|incluye\w*|contiene\w*|debe\w*|puede\w*|existe\w*|sirve\w*|exig\w+|"
    r"entiende\w*|entenderá\w*|considera\w*|considerará\w*|está\w*|estará\w*|ejecut\w+|"
    r"guarda\w*|almacena\w*|define\w*|muestra\w*|necesita\w*|proporciona\w*|quedará\w*)\b",
    re.IGNORECASE,
)
_QUANTITY = re.compile(
    r"\b(?:\d[\d.,]*|un|dos|tres|cuatro|cinco|seis|diez|quince|veinte|treinta)\s+"
    r"(?:días?|mes(?:es)?|años?|horas?|euros|por ciento|bits|miembros|vocales)|\d\s?%",
    re.IGNORECASE,
)
_ANAPHORA = re.compile(
    r"^(?:est[aeo]s?|dich[ao]s?|el mismo|los mismos|la misma|ell[ao]s?|asimismo|igualmente|"
    r"no obstante|téngase|se modifica|se añade|a tal efecto|al efecto|en tal caso|en este caso)\b",
    re.IGNORECASE,
)


def excerpt_score(sentence: str) -> int:
    """How usable a sentence is for one self-contained question. Negative means unusable."""
    score = 0
    if sentence.endswith(":") or not re.match(r"[«\"A-ZÁÉÍÓÚÑ\[–a-z0-9]", sentence):
        return -5
    if sentence[0].islower() and not re.match(r"[a-zñ]{1,2}\)|[a-z]+[0-9.-]", sentence):
        return -5
    if not _VERB.search(sentence):
        return -1
    score += 2 * bool(_QUANTITY.search(sentence))
    score += bool(re.search(r"/(?:etc|var|usr|proc|dev|boot)/|[a-z]+-[a-z]+|«[^»]+»", sentence))
    score -= 2 * bool(_ANAPHORA.match(sentence))
    return score


def sentences(text: str, low: int = 12, high: int = 42) -> list[str]:
    """Usable sentences, best first; every one is a literal span of ``text``."""
    parts = [s.strip() for p in text.split("\n") for s in re.split(r"(?<=[.;:])\s+", p)]
    found = [s for s in parts if low <= len(s.split()) <= high and excerpt_score(s) >= 0]
    return sorted(found, key=lambda s: -excerpt_score(s))


def _take(rng, passages, target, per_group, used, per_passage=1):
    """Whole groups at random until ``target`` slots are filled: ``(passage, excerpt)`` pairs."""
    by_group = defaultdict(list)
    for p in passages:
        if p["group"] not in used:
            for order, excerpt in enumerate(sentences(p["text"])[:per_passage]):
                by_group[p["group"]].append((order, p, excerpt))
    names = sorted(by_group)
    rng.shuffle(names)
    out = []
    for group in names:
        if len(out) >= target:
            break
        rows = by_group[group]
        rng.shuffle(rows)
        used.add(group)
        out += rows[: min(per_group, target - len(out))]
    if per_passage > 1:
        out.sort(key=lambda row: row[0])  # second excerpts are spares: they rank last
    return [(p, excerpt) for _, p, excerpt in out]


def draw_slots(corpora: dict[str, list[dict]], seed: int = DRAW_SEED) -> list[dict]:
    """Authoring slots with a hidden set name, in random order. Groups never cross sets."""
    rng = random.Random(seed)
    used: set[str] = set()
    slots = []

    def add(name, rows):
        for i, (p, excerpt) in enumerate(rows):
            slots.append({"set": name, "rank": i, "passage": p, "excerpt": excerpt})

    for name in ("TEST-A", "RESERVE-A"):
        for norms, quota in QUOTAS:
            pool = [p for p in corpora["A"] if p["source"] in norms]
            add(f"{name}|{norms[0]}", _take(rng, pool, round(quota * SPARE + 0.5), 2, used))
    for name in ("TEST-B", "RESERVE-B"):
        add(name, _take(rng, corpora["B"], round(SIZES[name] * SPARE), 2, used))
    add("PILOT-B", _take(rng, corpora["B"], 24, 2, used))
    add("PILOT-A", _take(rng, corpora["A"], 48, 1, used))
    add("CAL", _take(rng, corpora["A"], 240, 2, used))
    add("TRAIN", _take(rng, corpora["A"], 10**6, 10**6, used, 6))
    train = [s for s in slots if s["set"] == "TRAIN"]
    keep = {id(s) for s in train[:1650]}
    slots = [s for s in slots if s["set"] != "TRAIN" or id(s) in keep]
    rng.shuffle(slots)
    for i, slot in enumerate(slots):
        slot["slot"] = i
    return slots


def withhold(
    rows: list[dict],
    share: float = 0.25,
    seed: int = WITHHOLD_SEED,
    blocked: frozenset[str] | set[str] = frozenset(),
) -> set[str]:
    """Groups removed from the index: exactly ``share`` of the questions of every set.

    ``blocked`` groups stay in the index, because their answers seem to be elsewhere in it.
    """
    rng = random.Random(seed)
    out: set[str] = set()
    for name in sorted({r["set"] for r in rows}):
        count: dict[str, int] = defaultdict(int)
        for r in rows:
            if r["set"] == name:
                count[r["group"]] += 1
        target = round(share * sum(count.values()))
        order = sorted(set(count) - set(blocked))
        rng.shuffle(order)
        got = 0
        for group in order:
            if got + count[group] <= target:
                out.add(group)
                got += count[group]
        if got != target:
            raise ValueError(f"cannot withhold exactly {target} questions in {name}: got {got}")
    return out
