"""Prompts of the study. Their text is frozen with PRE-RAG-001."""

from __future__ import annotations

WITH_CONTEXT = (
    "Responde a la pregunta usando solo los fragmentos. Da una única frase breve.\n"
    "Si los fragmentos no contienen la respuesta, escribe exactamente: NO CONSTA.\n\n"
    "Fragmentos:\n{passages}\n\nPregunta: {question}"
)
CLOSED_BOOK = (
    "Responde a la pregunta en una única frase breve.\n"
    "Si no lo sabes, escribe exactamente: NO LO SÉ.\n\nPregunta: {question}"
)
P_TRUE = (
    "Fragmentos:\n{passages}\n\nPregunta: {question}\nRespuesta propuesta: {answer}\n\n"
    "¿Es correcta la respuesta propuesta? Contesta con una sola palabra: Sí o No."
)
YES, NO = "Sí", "No"


def format_passages(passages: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {p['title']}\n{p['text']}" for i, p in enumerate(passages, start=1))
