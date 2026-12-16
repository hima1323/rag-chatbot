"""Exact inner-product vector search: FAISS when installed, NumPy otherwise."""

from __future__ import annotations

from typing import Any

import numpy as np


class VectorIndex:
    """Flat (exact) inner-product index over L2-normalised vectors, i.e. cosine similarity.

    For a few thousand chunks an exact search is both fastest and most accurate; FAISS's
    ``IndexFlatIP`` is used when available purely for speed on larger corpora.
    """

    def __init__(self, use_faiss: bool = True) -> None:
        self._faiss: Any = None
        self._index: Any = None
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        if use_faiss:
            try:
                import faiss

                self._faiss = faiss
            except ImportError:
                self._faiss = None

    @property
    def backend(self) -> str:
        return "faiss" if self._faiss is not None else "numpy"

    def __len__(self) -> int:
        return int(self._vectors.shape[0])

    def build(self, vectors: np.ndarray) -> VectorIndex:
        self._vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if self._faiss is not None and len(self._vectors):
            self._index = self._faiss.IndexFlatIP(self._vectors.shape[1])
            self._index.add(self._vectors)
        return self

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(scores, ids)`` of the ``k`` most similar vectors, best first."""
        n = len(self)
        if n == 0:
            return np.zeros(0), np.zeros(0, dtype=int)
        k = min(k, n)
        q = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        if self._index is not None:
            scores, ids = self._index.search(q, k)
            return scores[0].astype(float), ids[0].astype(int)
        sims = (self._vectors @ q[0]).astype(float)
        ids = np.argsort(-sims, kind="stable")[:k]
        return sims[ids], ids

    def all_scores(self, query: np.ndarray) -> np.ndarray:
        if len(self) == 0:
            return np.zeros(0)
        return (self._vectors @ query.reshape(-1).astype(np.float32)).astype(float)
