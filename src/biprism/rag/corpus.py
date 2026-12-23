"""Public Spanish corpora: download, parse and cut into passages. Standard library only.

Corpus A: consolidated Spanish law from the BOE open-data API. Corpus B: the Spanish edition
of The Debian Administrator's Handbook. Raw and processed text stay local; the repository
keeps only hashes and this deterministic preparation.
"""

from __future__ import annotations

import re
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

BOE_API = "https://www.boe.es/datosabiertos/api/legislacion-consolidada/id/{}/texto"
DEBIAN = "https://www.debian.org/doc/manuals/debian-handbook/{}"
CUTOFF = "20261222"
MIN_WORDS, MAX_WORDS = 40, 150
NORMS = {
    "BOE-A-2022-7191": "Esquema Nacional de Seguridad (RD 311/2022)",
    "BOE-A-2010-1331": "Esquema Nacional de Interoperabilidad (RD 4/2010)",
    "BOE-A-2017-12902": "Ley 9/2017 de Contratos del Sector Público",
    "BOE-A-2015-10565": "Ley 39/2015 del Procedimiento Administrativo Común",
    "BOE-A-2015-10566": "Ley 40/2015 de Régimen Jurídico del Sector Público",
    "BOE-A-2018-16673": "Ley Orgánica 3/2018 de Protección de Datos (LOPDGDD)",
    "BOE-A-2021-5032": "RD 203/2021 de actuación por medios electrónicos",
    "BOE-A-2018-12257": "RDL 12/2018 de seguridad de las redes y sistemas de información",
    "BOE-A-2021-1192": "RD 43/2021 de seguridad de las redes y sistemas de información",
    "BOE-A-2011-7630": "Ley 8/2011 de protección de infraestructuras críticas",
    "BOE-A-2011-8849": "RD 704/2011 de protección de infraestructuras críticas",
    # Development only (TRAIN and CAL): no test question comes from these five.
    "BOE-A-2022-10757": "Ley 11/2022 General de Telecomunicaciones",
    "BOE-A-2003-20977": "Ley 38/2003 General de Subvenciones",
    "BOE-A-2002-13758": "Ley 34/2002 de servicios de la sociedad de la información (LSSI)",
    "BOE-A-2013-12887": "Ley 19/2013 de transparencia, acceso a la información y buen gobierno",
    "BOE-A-2020-14046": "Ley 6/2020 de servicios electrónicos de confianza",
}
_MEASURE = re.compile(r"\[(?:org|op|mp)(?:\.[a-z0-9]+)+\]\.?$")
_ES = frozenset("el la los las de que en un una para por con se es del al lo su como más".split())
_EN = frozenset("the of to and is in that for with this you are be it on as".split())


def words(text: str) -> int:
    return len(text.split())


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _fetch(url: str, accept: str) -> bytes:
    request = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "biprism"})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - fixed https hosts
        return response.read()


def download(raw_dir: str | Path) -> list[Path]:
    """Fetch every source once. Existing files are kept, never replaced."""
    raw = Path(raw_dir)
    (raw / "boe").mkdir(parents=True, exist_ok=True)
    (raw / "debian").mkdir(parents=True, exist_ok=True)
    done = []
    for norm in NORMS:
        path = raw / "boe" / f"{norm}.xml"
        if not path.exists():
            path.write_bytes(_fetch(BOE_API.format(norm), "application/xml"))
        done.append(path)
    index = raw / "debian" / "index.es.html"
    if not index.exists():
        index.write_bytes(_fetch(DEBIAN.format("index.es.html"), "text/html"))
    done.append(index)
    links = set(re.findall(r'href="([^"#:/]+\.es\.html)"', index.read_text(encoding="utf-8")))
    for name in sorted(links - {"index.es.html"}):
        path = raw / "debian" / name
        if not path.exists():
            path.write_bytes(_fetch(DEBIAN.format(name), "text/html"))
        done.append(path)
    return done


def chunk(paragraphs: list[str], limit: int = MAX_WORDS) -> list[str]:
    """Join paragraphs up to ``limit`` words; split longer ones at sentence ends."""
    units: list[str] = []
    for paragraph in paragraphs:
        if words(paragraph) <= limit:
            units.append(paragraph)
            continue
        buffer = ""
        for sentence in re.split(r"(?<=[.;:])\s+", paragraph):
            if buffer and words(buffer) + words(sentence) > limit:
                units.append(buffer)
                buffer = sentence
            else:
                buffer = f"{buffer} {sentence}".strip()
        if buffer:
            units.append(buffer)
    out: list[str] = []
    current: list[str] = []
    for unit in units:
        if current and sum(map(words, current)) + words(unit) > limit:
            out.append("\n".join(current))
            current = [unit]
        else:
            current.append(unit)
    if current:
        out.append("\n".join(current))
    return out


def _passages(corpus: str, source: str, group: str, title: str, paragraphs: list[str]):
    kept = [c for c in chunk([p for p in paragraphs if words(p) > 3]) if words(c) >= MIN_WORDS]
    return [
        {
            "passage_id": f"{group}#{i}",
            "corpus": corpus,
            "source": source,
            "group": group,
            "title": title,
            "text": text,
        }
        for i, text in enumerate(kept)
    ]


def parse_boe(path: str | Path) -> list[dict]:
    """Articles and annexes of one consolidated norm, in the version in force at CUTOFF."""
    path = Path(path)
    norm = path.stem
    out: list[dict] = []
    for n, block in enumerate(ET.parse(path).getroot().iter("bloque")):
        name = clean(block.get("titulo") or "")
        if block.get("tipo") != "precepto" and "anexo" not in name.lower():
            continue
        versions = [
            v
            for v in block.findall("version")
            if (v.get("fecha_vigencia") or v.get("fecha_publicacion") or "0") <= CUTOFF
        ]
        if not versions:
            continue
        version = versions[-1]
        in_table = {id(p) for t in version.iter("table") for p in t.iter("p")}
        texts = [
            clean("".join(p.itertext()))
            for p in version.iter("p")
            if id(p) not in in_table and not (p.get("class") or "").startswith("nota")
        ]
        key = block.get("id") or f"b{n}"
        parts: list[tuple[str, str, list[str]]] = [(key, name, [])]
        for text in texts:
            if norm == "BOE-A-2022-7191" and _MEASURE.search(text) and words(text) < 16:
                parts.append((f"{key}-m{len(parts)}", f"{name}, {text.rstrip('.')}", []))
            else:
                parts[-1][2].append(text)
        for part_key, title, body in parts:
            heading = next((t for t in body[:1] if t.lower().startswith(("artículo", "anexo"))), "")
            full = heading.rstrip(".") if heading else title
            out += _passages("A", norm, f"{norm}:{part_key}", f"{NORMS[norm]}. {full}", body)
    return out


class _Sections(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.sections: list[tuple[str, list[str]]] = []
        self._text: str | None = None
        self._head: str | None = None
        self._pre = 0

    def _flush(self) -> None:
        if self._text is not None:
            text = clean(self._text)
            if text and self.sections:
                self.sections[-1][1].append(text)
            self._text = None

    def handle_starttag(self, tag, attrs) -> None:
        if tag in ("h2", "h3"):
            self._flush()
            self._head = ""
        elif tag == "pre":
            self._pre += 1
        elif tag in ("p", "div") and dict(attrs).get("class") == "para":
            self._flush()
            self._text = ""

    def handle_endtag(self, tag) -> None:
        if tag in ("h2", "h3") and self._head is not None:
            self.sections.append((clean(self._head), []))
            self._head = None
        elif tag == "pre":
            self._pre = max(0, self._pre - 1)
        elif tag in ("p", "div", "li"):
            self._flush()

    def handle_data(self, data) -> None:
        if self._head is not None:
            self._head += data
        elif self._text is not None and not self._pre:
            self._text += data


def is_english(text: str) -> bool:
    tokens = text.lower().split()
    return sum(t in _EN for t in tokens) > sum(t in _ES for t in tokens)


def parse_debian(path: str | Path) -> list[dict]:
    """Sections of one handbook page, without code blocks or untranslated paragraphs."""
    path = Path(path)
    parser = _Sections()
    parser.feed(path.read_text(encoding="utf-8"))
    parser._flush()
    page = path.name.removesuffix(".es.html")
    out: list[dict] = []
    for i, (title, body) in enumerate(parser.sections):
        kept = [p for p in body if not is_english(p)]
        heading = f"Manual del Administrador de Debian. {title}"
        out += _passages("B", "debian-handbook", f"debian:{page}:{i}", heading, kept)
    return out


def build(raw_dir: str | Path) -> dict[str, list[dict]]:
    """All passages of both corpora. Exact duplicate texts keep the first occurrence."""
    raw = Path(raw_dir)
    corpora = {
        "A": [p for norm in NORMS for p in parse_boe(raw / "boe" / f"{norm}.xml")],
        "B": [
            p
            for path in sorted((raw / "debian").glob("*.es.html"))
            if path.name != "index.es.html"
            for p in parse_debian(path)
        ],
    }
    for name, passages in corpora.items():
        seen: set[str] = set()
        corpora[name] = [p for p in passages if not (p["text"] in seen or seen.add(p["text"]))]
    return corpora
