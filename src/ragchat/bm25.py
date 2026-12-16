"""Okapi BM25 sparse retrieval, implemented with NumPy (no extra dependency)."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from ragchat.text import tokenize


class BM25:
    """Okapi BM25 (Robertson & Zaragoza, 2009) with the usual ``k1`` and ``b`` parameters.

    The IDF uses the "plus one" form ``log(1 + (N - df + 0.5) / (df + 0.5))`` so scores
    are never negative, even for terms that appear in most documents.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0)
        self.doc_len: np.ndarray = np.zeros(0)
        self.avgdl = 0.0
        self._tf: list[dict[int, int]] = []

    def fit(self, texts: Sequence[str]) -> BM25:
        docs = [tokenize(t) for t in texts]
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        self.vocab = {term: i for i, term in enumerate(sorted(df))}
        n = len(docs)
        self.idf = np.array(
            [math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in sorted(df)], dtype=float
        )
        self.doc_len = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if n else 0.0
        self._tf = [{self.vocab[t]: c for t, c in Counter(d).items()} for d in docs]
        return self

    def __len__(self) -> int:
        return len(self._tf)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every indexed text for ``query``."""
        out = np.zeros(len(self._tf))
        if not self._tf:
            return out
        q_ids = [self.vocab[t] for t in set(tokenize(query)) if t in self.vocab]
        if not q_ids:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        for j, tf in enumerate(self._tf):
            s = 0.0
            for q in q_ids:
                f = tf.get(q)
                if f:
                    s += self.idf[q] * f * (self.k1 + 1) / (f + norm[j])
            out[j] = s
        return out
