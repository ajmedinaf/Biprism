"""From authored stems to the frozen question files: automatic checks, sets, withheld groups.

An authored line is ``slot|stem|answer span``. The stem carries no law or manual name; one uniform
prefix is added here. No check in this module is a human review, and none claims to be.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from biprism.rag.corpus import build as build_corpora
from biprism.rag.draw import QUOTAS, SIZES, withhold
from biprism.rag.retrieval import BM25
from biprism.rag.store import sha256, write_jsonl
from biprism.rag.text_es import STOPWORDS, contains_es, normalize_es, search_tokens
from biprism.runner.config import RunnerError

PREFIX = {
    "BOE-A-2015-10565": "la Ley 39/2015 del Procedimiento Administrativo Común",
    "BOE-A-2015-10566": "la Ley 40/2015 de Régimen Jurídico del Sector Público",
    "BOE-A-2017-12902": "la Ley 9/2017 de Contratos del Sector Público",
    "BOE-A-2018-16673": "la Ley Orgánica 3/2018 de Protección de Datos",
    "BOE-A-2022-7191": "el Esquema Nacional de Seguridad",
    "BOE-A-2010-1331": "el Esquema Nacional de Interoperabilidad",
    "BOE-A-2021-5032": "el Real Decreto 203/2021 de actuación por medios electrónicos",
    "BOE-A-2018-12257": "el Real Decreto-ley 12/2018 de seguridad de las redes",
    "BOE-A-2021-1192": "el Real Decreto 43/2021 de seguridad de las redes",
    "BOE-A-2011-7630": "la Ley 8/2011 de infraestructuras críticas",
    "BOE-A-2011-8849": "el Real Decreto 704/2011 de infraestructuras críticas",
    "BOE-A-2022-10757": "la Ley 11/2022 General de Telecomunicaciones",
    "BOE-A-2003-20977": "la Ley 38/2003 General de Subvenciones",
    "BOE-A-2002-13758": "la Ley 34/2002 de servicios de la sociedad de la información",
    "BOE-A-2013-12887": "la Ley 19/2013 de transparencia",
    "BOE-A-2020-14046": "la Ley 6/2020 de servicios electrónicos de confianza",
    "debian-handbook": "el Manual del Administrador de Debian",
}
MAX_ANSWER_WORDS = 25
NEAR_DUPLICATE = 0.8
ELSEWHERE_OVERLAP = 0.6
ELSEWHERE_DEPTH = 10
_POINTS_AWAY = re.compile(
    r"\b(?:es[aeo]s?|est[aeo]s?|dich[ao]s?|(?:apartado|artículo|párrafo)s? (?:anterior|siguiente)\w*"
    r"|el (?:texto|fragmento))\b",
    re.IGNORECASE,
)


def terms(text: str) -> frozenset[str]:
    return frozenset(t for t in search_tokens(text) if t not in STOPWORDS)


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def problem(stem: str, answer: str, slot: dict) -> str | None:
    """The first automatic check that a line fails, or None."""
    question = f"Según {PREFIX[slot['passage']['source']]}, ¿{stem}?"
    if answer not in slot["excerpt"] or answer not in slot["passage"]["text"]:
        return "answer is not a literal span"
    if len(answer.split()) > MAX_ANSWER_WORDS:
        return "answer too long"
    if not 6 <= len(question.split()) <= 40:
        return "question length"
    if _POINTS_AWAY.search(stem) or _POINTS_AWAY.search(answer):
        return "refers to text the reader cannot see"
    if contains_es(stem, answer):
        return "question contains the answer"
    return None


def read_authored(folder: Path) -> dict[int, tuple[str, str]]:
    out: dict[int, tuple[str, str]] = {}
    for path in sorted(folder.glob("a*.txt")):
        for line in path.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            number, stem, answer = line.split("|")
            if int(number) in out:
                raise RunnerError(f"slot {number} was authored twice")
            if answer != "x":
                out[int(number)] = (stem.strip(), answer.strip())
    return out


def _protected(name: str) -> bool:
    return name.startswith(("TEST", "RESERVE"))


def select(slots: list[dict], authored: dict[int, tuple[str, str]]) -> tuple[list[dict], Counter]:
    """Valid questions, cut to the size of every set in the order of the draw."""
    dropped: Counter = Counter()
    valid, seen = [], set()
    # Test and reserve go first, so a duplicate is always removed from the other sets.
    for slot in sorted(slots, key=lambda s: (not _protected(s["set"]), s["set"], s["rank"])):
        if slot["slot"] not in authored:
            dropped["not authored"] += 1
            continue
        stem, answer = authored[slot["slot"]]
        reason = problem(stem, answer, slot)
        p = slot["passage"]
        question = f"Según {PREFIX[p['source']]}, ¿{stem}?"
        if reason is None and normalize_es(question) in seen:
            reason = "duplicate question"
        words = (terms(stem), terms(slot["excerpt"]))
        if reason is None and not _protected(slot["set"]):
            for other in valid:
                if not _protected(other["_set"]):
                    break
                if (
                    jaccard(words[1], other["_terms"][1]) >= NEAR_DUPLICATE
                    or jaccard(words[0], other["_terms"][0]) >= NEAR_DUPLICATE
                ):
                    reason = "near duplicate of a test question"
                    break
        if reason:
            dropped[reason] += 1
            continue
        seen.add(normalize_es(question))
        valid.append(
            {
                "id": f"q{slot['slot']:04d}",
                "set": slot["set"].split("|")[0],
                **{k: p[k] for k in ("corpus", "source", "group", "passage_id")},
                "question": question,
                "answer": answer,
                "excerpt": slot["excerpt"],
                "_set": slot["set"],
                "_terms": words,
            }
        )
    limits = {f"{t}|{n[0]}": q for t in ("TEST-A", "RESERVE-A") for n, q in QUOTAS} | SIZES
    taken: Counter = Counter()
    out = []
    for row in valid:
        if taken[row["_set"]] < limits[row["_set"]]:
            taken[row["_set"]] += 1
            out.append({k: v for k, v in row.items() if not k.startswith("_")})
        else:
            dropped["spare"] += 1
    return out, dropped


def answered_elsewhere(rows: list[dict], corpora: dict[str, list[dict]]) -> set[str]:
    """Groups with a question whose answer also seems to be in another group's passage."""
    engines = {name: BM25(passages) for name, passages in corpora.items()}
    out = set()
    for row in rows:
        asked = terms(row["question"])
        found, _ = engines[row["corpus"]].search(row["question"], ELSEWHERE_DEPTH)
        for p in found:
            share = len(asked & terms(f"{p['title']} {p['text']}")) / len(asked)
            if (
                p["group"] != row["group"]
                and share >= ELSEWHERE_OVERLAP
                and contains_es(p["text"], row["answer"])
            ):
                out.add(row["group"])
    return out


def make(work: Path) -> dict:
    """Write ``questions-{a,b}.jsonl`` and ``index-{a,b}.jsonl`` under ``work/frozen``."""
    slots = json.loads((work / "slots.json").read_text(encoding="utf-8"))
    corpora = build_corpora(work / "raw")
    rows, dropped = select(slots, read_authored(work / "authored"))
    blocked = answered_elsewhere(rows, corpora)
    away = withhold(rows, blocked=blocked)
    out = work / "frozen"
    out.mkdir(exist_ok=True)
    for row in rows:
        row["withheld"] = row["group"] in away
    files = {}
    for name in ("A", "B"):
        part = sorted((r for r in rows if r["corpus"] == name), key=lambda r: r["id"])
        write_jsonl(out / f"questions-{name.lower()}.jsonl", part)
        index = [p for p in corpora[name] if p["group"] not in away]
        write_jsonl(out / f"index-{name.lower()}.jsonl", index)
        files |= {
            f: sha256(out / f)
            for f in (f"questions-{name.lower()}.jsonl", f"index-{name.lower()}.jsonl")
        }
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"questions": 0, "withheld": 0})
    for row in rows:
        counts[row["set"]]["questions"] += 1
        counts[row["set"]]["withheld"] += row["withheld"]
    record = {
        "sets": dict(sorted(counts.items())),
        "dropped": dict(sorted(dropped.items())),
        "groups_not_eligible_for_withholding": len(blocked),
        "passages": {k: len(v) for k, v in corpora.items()},
        "sha256": files,
    }
    (out / "build.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return record


if __name__ == "__main__":
    print(json.dumps(make(Path(sys.argv[1])), indent=2, ensure_ascii=False))
