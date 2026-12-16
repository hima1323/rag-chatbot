"""Sparse, dense and hybrid retrieval with optional reranking and MMR diversification."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ragchat.bm25 import BM25
from ragchat.embeddings import Embedder
from ragchat.fusion import reciprocal_rank_fusion, weighted_fusion
from ragchat.rerank import Reranker, apply_reranker
from ragchat.types import Chunk, RetrievedChunk
from ragchat.vector_index import VectorIndex

MODES = ("bm25", "dense", "hybrid")


class Retriever:
    """Index chunks once, then retrieve with any mode.

    ``mode="hybrid"`` runs BM25 and dense search over a candidate pool of ``fetch_k`` each and
    merges them with Reciprocal Rank Fusion (``fusion="rrf"``) or a weighted sum of
    normalised scores (``fusion="weighted"``, weight ``alpha`` on dense).
    """

    def __init__(
        self, embedder: Embedder, reranker: Reranker | None = None, use_faiss: bool = True
    ) -> None:
        self.embedder = embedder
        self.reranker = reranker
        self.bm25 = BM25()
        self.index = VectorIndex(use_faiss=use_faiss)
        self.chunks: list[Chunk] = []
        self.embeddings = np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.chunks)

    def build(self, chunks: Sequence[Chunk]) -> Retriever:
        self.chunks = list(chunks)
        texts = [c.text for c in self.chunks]
        self.bm25.fit(texts)
        self.embedder.fit(texts)
        self.embeddings = (
            self.embedder.encode(texts) if texts else np.zeros((0, 1), dtype=np.float32)
        )
        self.index.build(self.embeddings)
        return self

    # -- individual retrievers ------------------------------------------------------------
    def _bm25_scores(self, query: str) -> np.ndarray:
        return self.bm25.scores(query)

    def _dense_scores(self, query: str) -> np.ndarray:
        q = self.embedder.encode([query], is_query=True)[0]
        return self.index.all_scores(q)

    @staticmethod
    def _top(scores: np.ndarray, k: int, positive_only: bool = False) -> list[int]:
        order = np.argsort(-scores, kind="stable")[:k]
        if positive_only:
            order = order[scores[order] > 0]
        return [int(i) for i in order]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        fetch_k: int = 30,
        fusion: str = "rrf",
        alpha: float = 0.5,
        rrf_k: int = 60,
        rerank: bool = True,
        mmr_lambda: float | None = None,
    ) -> list[RetrievedChunk]:
        if mode not in MODES:
            raise ValueError(f"Unknown retrieval mode {mode!r}; choose from {MODES}")
        if not self.chunks or not query.strip():
            return []
        pool = max(top_k, fetch_k)
        sparse = self._bm25_scores(query) if mode in ("bm25", "hybrid") else None
        dense = self._dense_scores(query) if mode in ("dense", "hybrid") else None

        if mode == "bm25":
            assert sparse is not None
            ids = self._top(sparse, pool, positive_only=True)
            fused = {i: float(sparse[i]) for i in ids}
        elif mode == "dense":
            assert dense is not None
            ids = self._top(dense, pool)
            fused = {i: float(dense[i]) for i in ids}
        else:
            assert sparse is not None and dense is not None
            if fusion == "rrf":
                fused = reciprocal_rank_fusion(
                    [self._top(sparse, pool, positive_only=True), self._top(dense, pool)],
                    k=rrf_k,
                    weights=[1.0 - alpha, alpha] if alpha != 0.5 else None,
                )
            elif fusion == "weighted":
                combined = weighted_fusion(
                    {"bm25": sparse, "dense": dense}, {"bm25": 1.0 - alpha, "dense": alpha}
                )
                fused = {i: float(combined[i]) for i in self._top(combined, pool)}
            else:
                raise ValueError(f"Unknown fusion {fusion!r}; use 'rrf' or 'weighted'")

        ranked = sorted(fused, key=lambda i: (-fused[i], i))[:pool]
        candidates = [
            RetrievedChunk(
                chunk=self.chunks[i],
                score=fused[i],
                rank=r,
                source=mode,
                scores={
                    **({"bm25": float(sparse[i])} if sparse is not None else {}),
                    **({"dense": float(dense[i])} if dense is not None else {}),
                },
            )
            for r, i in enumerate(ranked, start=1)
        ]
        if rerank and self.reranker is not None:
            candidates = apply_reranker(self.reranker, query, candidates, len(candidates))
        if mmr_lambda is not None:
            candidates = self._mmr(query, candidates, top_k, mmr_lambda)
        return [
            RetrievedChunk(c.chunk, c.score, r, c.source, c.scores)
            for r, c in enumerate(candidates[:top_k], start=1)
        ]

    def _mmr(
        self, query: str, cands: list[RetrievedChunk], k: int, lam: float
    ) -> list[RetrievedChunk]:
        """Maximal Marginal Relevance (Carbonell & Goldstein, 1998) to avoid near-duplicates."""
        if len(cands) <= 1:
            return cands
        pos = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        vecs = np.stack([self.embeddings[pos[c.chunk.chunk_id]] for c in cands])
        rel = np.array([c.score for c in cands], dtype=float)
        rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-12)
        chosen: list[int] = [0]
        while len(chosen) < min(k, len(cands)):
            best, best_val = -1, -np.inf
            for i in range(len(cands)):
                if i in chosen:
                    continue
                redundancy = float(np.max(vecs[chosen] @ vecs[i]))
                val = lam * rel[i] - (1 - lam) * redundancy
                if val > best_val:
                    best, best_val = i, val
            chosen.append(best)
        rest = [i for i in range(len(cands)) if i not in chosen]
        return [cands[i] for i in chosen + rest]
