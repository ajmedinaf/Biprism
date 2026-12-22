"""A small TF-IDF text encoder (numpy only) for the text-only shortcut baseline.

Vocabulary and IDF come from the texts passed to ``fit`` and use no labels. For the
held-out evaluation the encoder is fitted on development texts only.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"[a-z0-9']+")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Tfidf:
    def __init__(self, min_df: int = 3, max_features: int = 3000) -> None:
        self.min_df, self.max_features = min_df, max_features

    def fit(self, texts: list[str]) -> Tfidf:
        df: Counter[str] = Counter()
        for text in texts:
            df.update(set(tokens(text)))
        kept = [(w, c) for w, c in df.items() if c >= self.min_df]
        kept.sort(key=lambda wc: (-wc[1], wc[0]))
        kept = kept[: self.max_features]
        self.vocab_ = {w: i for i, (w, _) in enumerate(kept)}
        n = len(texts)
        self.idf_ = np.array([np.log((1 + n) / (1 + c)) + 1.0 for _, c in kept])
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), len(self.vocab_)))
        for row, text in enumerate(texts):
            for word, count in Counter(tokens(text)).items():
                col = self.vocab_.get(word)
                if col is not None:
                    out[row, col] = count
        out *= self.idf_
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms
