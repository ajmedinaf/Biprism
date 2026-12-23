"""Spanish text rules: normalisation, search tokens and abstention. Standard library only.

``biprism.core.grading`` stays unchanged: it is English-only and is used by closed studies.
"""

from __future__ import annotations

import re
import unicodedata

ABSTAIN_START = ("no consta", "no lo se")
ABSTAIN_PATTERNS = (
    r"\blos fragmentos (?:proporcionados )?no "
    r"(?:contienen|mencionan|indican|especifican|incluyen|proporcionan)\b",
    r"\bno (?:aparece|figura|se menciona|se indica|se especifica) en los fragmentos\b",
    r"\bla informacion no (?:aparece|figura|consta)\b",
)
_ARTICLES = {"el", "la", "los", "las", "un", "una", "unos", "unas", "lo"}
STOPWORDS = frozenset(
    "el la los las lo un una unos unas de del al a ante bajo con contra desde en entre hacia "
    "hasta para por segun sin sobre tras y e o u ni que se su sus es son ser como mas cual "
    "cuales quien quienes donde cuando cuanto cuantos cuanta cuantas este esta estos estas "
    "ese esa esos esas no si".split()
)


def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))


def normalize_es(text: str) -> str:
    """Lowercase, no accents or punctuation, no articles, numbers in one form.

    ``10.000`` becomes ``10000`` and ``3,5`` becomes ``3.5`` (Spanish conventions).
    """
    text = strip_accents(text).lower()
    text = re.sub(r"(?<![\d.,])\d{1,3}(?:\.\d{3})+(?![\d.])", lambda m: m[0].replace(".", ""), text)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    text = re.sub(r"[^\w\s.]", " ", text)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    return " ".join(w for w in text.split() if w not in _ARTICLES)


def search_tokens(text: str) -> list[str]:
    """Lowercase, accent-free word tokens for BM25. Technical names keep inner ``-._/``."""
    text = strip_accents(text).lower()
    return re.findall(r"[a-z0-9_]+(?:[-./][a-z0-9_]+)*", text)


def is_abstention_es(answer: str) -> bool:
    """True when the answer opens with an abstention phrase or its first sentence is one."""
    plain = " ".join(re.sub(r"[^\w\s.]", " ", strip_accents(answer).lower()).split())
    if plain.startswith(ABSTAIN_START):
        return True
    first = re.split(r"\.(?:\s|$)", plain, maxsplit=1)[0]
    return any(re.search(p, first) for p in ABSTAIN_PATTERNS)


def contains_es(answer: str, target: str) -> bool:
    """True when the normalised target is a whole-word span of the normalised answer."""
    goal = normalize_es(target)
    return bool(goal) and f" {goal} " in f" {normalize_es(answer)} "


def equivalent_es(a: str, b: str) -> bool:
    return normalize_es(a) == normalize_es(b)
