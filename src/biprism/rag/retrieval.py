"""BM25 over one passage index, and the retrieval signals. Numpy only."""

from __future__ import annotations

from collections import Counter

import numpy as np

from biprism.rag.text_es import STOPWORDS, search_tokens

SIGNALS = ("bm25_top1", "bm25_margin", "bm25_mean", "idf_overlap", "n_prompt_tokens")


class BM25:
    def __init__(self, passages: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        if not passages:
            raise ValueError("the index is empty")
        self.passages = passages
        docs = [self._tokens(f"{p['title']} {p['text']}") for p in passages]
        self.sets = [set(d) for d in docs]
        lengths = np.array([len(d) for d in docs], dtype=float)
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        postings: dict[str, list[tuple[int, int]]] = {}
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                postings.setdefault(term, []).append((i, tf))
        n = len(docs)
        self.idf = {
            t: float(np.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))) for t, p in postings.items()
        }
        self.max_idf = float(np.log(1 + (n + 0.5) / 0.5))
        self.weights = {}
        for term, posting in postings.items():
            rows = np.array([i for i, _ in posting])
            tf = np.array([f for _, f in posting], dtype=float)
            self.weights[term] = (rows, self.idf[term] * tf * (k1 + 1) / (tf + norm[rows]))

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return [t for t in search_tokens(text) if t not in STOPWORDS]

    def search(self, question: str, top_k: int) -> tuple[list[dict], dict[str, float]]:
        """The ``top_k`` passages (ties by index order) and the signals known before generation."""
        terms = sorted(set(self._tokens(question)))
        scores = np.zeros(len(self.passages))
        for term in terms:
            if term in self.weights:
                rows, weight = self.weights[term]
                scores[rows] += weight
        top = np.argsort(-scores, kind="stable")[:top_k]
        values = scores[top]
        idf = {t: self.idf.get(t, self.max_idf) for t in terms}
        found = set().union(*(self.sets[i] for i in top))
        total = sum(idf.values())
        return [self.passages[i] for i in top], {
            "bm25_top1": float(values[0]),
            "bm25_margin": float(values[0] - values[1]) if len(values) > 1 else float(values[0]),
            "bm25_mean": float(values.mean()),
            "idf_overlap": sum(v for t, v in idf.items() if t in found) / total if total else 0.0,
        }
