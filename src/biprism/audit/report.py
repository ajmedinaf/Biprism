"""Audit report in Spanish: Markdown, and one HTML file with no external resource."""

from __future__ import annotations

import html
from typing import Any

STATUS = {
    "CONFIRMED": (
        "Umbral confirmado",
        "El límite inferior del 95% del acierto queda en el objetivo o por encima.",
    ),
    "NOT_CONFIRMED": (
        "Umbral sin confirmar",
        "El acierto medido alcanza el objetivo, pero con esta muestra no se descarta que el real "
        "sea menor. Hacen falta más respuestas etiquetadas.",
    ),
    "BELOW_TARGET": (
        "Por debajo del objetivo",
        "El umbral elegido no alcanza el acierto objetivo en respuestas nuevas. La política no lo usa: "
        "manda todas las respuestas a revisión.",
    ),
    "NO_SAFE_THRESHOLD": (
        "Sin umbral válido",
        "Ningún umbral alcanza el acierto objetivo. Todas las respuestas van a revisión.",
    ),
}
LIMITS = [
    "Vale para el asistente, los documentos y el tipo de preguntas de esta muestra. Si cambia el "
    "modelo, el prompt, el buscador o los documentos, hay que repetir la auditoría.",
    "La calidad del resultado depende de la calidad de las etiquetas de correcto e incorrecto.",
    "Con pocos cientos de respuestas, el estado cambia con la semilla del reparto. Hay que fijarla "
    "antes de ver el resultado y no probar otras hasta que una pase.",
    "El acierto objetivo se refiere al conjunto de respuestas aceptadas, no a cada respuesta.",
    "No certifica la seguridad del asistente ni sustituye la revisión de decisiones sensibles.",
]


def pct(x: float | None) -> str:
    return "n/d" if x is None else f"{100 * x:.1f} %".replace(".", ",")


def _num(x: float) -> str:
    return f"{x:.3f}".replace(".", ",")


def _facts(r: dict[str, Any]) -> list[tuple[str, str]]:
    c, e = r["counts"], r["evaluation"]
    return [
        ("Acierto objetivo", pct(r["target_accuracy"])),
        ("Respuestas aceptadas sin revisión", f"{pct(e['coverage'])} ({e['accepted']})"),
        ("Acierto de las aceptadas", pct(e["accuracy"])),
        ("Límite inferior del 95% de ese acierto", pct(e["accuracy_low"])),
        ("Acierto sin filtro", pct(e["accuracy_without_filter"])),
        (
            "Errores que llegan al usuario",
            f"{e['errors_accepted']} con filtro, {e['errors_without_filter']} sin filtro",
        ),
        ("Abstenciones", f"{c['abstained']} de {c['questions']} preguntas"),
        ("Respuestas ambiguas, excluidas", str(c["ambiguous"])),
        ("Muestra", f"{c['calibration']} para calibrar, {c['evaluation']} para evaluar"),
        ("Semilla del reparto", str(r["seed"])),
        ("AUROC", _num(e["auroc"])),
        ("Error de calibración (ECE)", _num(e["ece"])),
        ("Brier", _num(e["brier"])),
    ]


def _signals(r: dict[str, Any]) -> list[tuple[str, str, str]]:
    ranked = sorted(r["single_signals"].items(), key=lambda kv: -kv[1]["auroc"])
    return [(k, _num(v["auroc"]), pct(v["coverage_at_target"])) for k, v in ranked]


def markdown(r: dict[str, Any]) -> str:
    title, text = STATUS[r["status"]]
    lines = ["# Biprism Audit", "", f"**{title}.** {text}", "", "| Medida | Valor |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in _facts(r)]
    lines += ["", "## Señales por separado", ""]
    lines += ["| Señal | AUROC | Cobertura al objetivo |", "|---|---|---|"]
    lines += [f"| {k.replace('|', '/')} | {a} | {c} |" for k, a, c in _signals(r)]
    lines += ["", "## Límites", "", *(f"- {x}" for x in LIMITS), ""]
    return "\n".join(lines)


def _curve(r: dict[str, Any]) -> str:
    """Accuracy of the accepted answers against coverage, from 50% to 100%."""
    w, h, left, top, bottom = 640, 300, 56, 16, 44
    x = lambda v: left + v * (w - left - 16)  # noqa: E731
    y = lambda v: top + (1 - (max(v, 0.5) - 0.5) / 0.5) * (h - top - bottom)  # noqa: E731
    points = " ".join(f"{x(p['coverage']):.1f},{y(p['accuracy']):.1f}" for p in r["curve"])
    grid = "".join(
        f'<line class="grid" x1="{left}" x2="{w - 16}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
        f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{100 * v:.0f} %</text>'
        for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    ) + "".join(
        f'<text x="{x(v):.1f}" y="{h - 24}" text-anchor="middle">{100 * v:.0f} %</text>'
        for v in (0, 0.25, 0.5, 0.75, 1)
    )
    goal = y(r["target_accuracy"])
    e = r["evaluation"]
    mark = ""
    if e["accepted"]:
        mark = f'<circle cx="{x(e["coverage"]):.1f}" cy="{y(e["accuracy"]):.1f}" r="5"/>'
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Acierto según la cobertura">{grid}'
        f'<line class="goal" x1="{left}" x2="{w - 16}" y1="{goal:.1f}" y2="{goal:.1f}"/>'
        f'<polyline points="{points}"/>{mark}'
        f'<text x="{(left + w) / 2}" y="{h - 6}" text-anchor="middle">'
        "Respuestas aceptadas sin revisión</text></svg>"
    )


CSS = """
:root{color-scheme:light dark;--ink:#1b1f24;--soft:#5b6470;--line:#d9dee4;--bg:#fff;--mark:#0b63c5}
@media(prefers-color-scheme:dark){:root{--ink:#e8ebef;--soft:#a3adb8;--line:#363d46;--bg:#15181c;
--mark:#6cb0ff}}
body{font:16px/1.5 system-ui,sans-serif;color:var(--ink);background:var(--bg);max-width:46rem;
margin:2rem auto;padding:0 1rem}h1{font-size:1.5rem}h2{font-size:1.1rem;margin-top:2rem}
table{border-collapse:collapse;width:100%}td,th{padding:.4rem .5rem;border-bottom:1px solid
var(--line);text-align:left}svg{width:100%;height:auto}svg text{font-size:12px;fill:var(--soft)}
.grid{stroke:var(--line)}.goal{stroke:var(--soft);stroke-dasharray:5 4}
polyline{fill:none;stroke:var(--mark);stroke-width:2}circle{fill:var(--mark)}
"""


def page(r: dict[str, Any]) -> str:
    title, text = STATUS[r["status"]]
    esc = html.escape
    facts = "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in _facts(r))
    signals = "".join(
        f"<tr><td>{esc(k)}</td><td>{a}</td><td>{c}</td></tr>" for k, a, c in _signals(r)
    )
    limits = "".join(f"<li>{esc(x)}</li>" for x in LIMITS)
    return (
        '<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width"><title>Biprism Audit</title>'
        f"<style>{CSS}</style></head><body><h1>Biprism Audit</h1>"
        f"<p><strong>{esc(title)}.</strong> {esc(text)}</p><table>{facts}</table>"
        "<h2>Acierto según cuántas respuestas se aceptan</h2>"
        f"{_curve(r)}<p>La línea discontinua es el objetivo. El punto es el umbral elegido.</p>"
        "<h2>Señales por separado</h2><table><tr><th>Señal</th><th>AUROC</th>"
        f"<th>Cobertura al objetivo</th></tr>{signals}</table>"
        f"<h2>Límites</h2><ul>{limits}</ul></body></html>\n"
    )
