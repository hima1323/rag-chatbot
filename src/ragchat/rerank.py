"""Second-stage rerankers.

A bi-encoder or BM25 is fast but scores the query and passage separately. A reranker looks at
the pair together and is much more precise, so it is applied to the top few candidates only.

* :class:`CrossEncoderReranker` — neural cross-encoder (default
  ``cross-encoder/ms-marco-MiniLM-L-6-v2``); needs the ``neural`` extra.
* :class:`SentenceReranker` — offline: scores each chunk by its best-matching sentence using
  the pipeline's own embedder, blended with the first-stage rank.
* :class:`LexicalReranker` — offline heuristic that rewards covering *all* query terms,
  matching query bigrams in order, and having the matched terms close together. These are
  the signals a cross-encoder learns first, so it fixes many of BM25's ordering mistakes.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any, Protocol

from ragchat.text import tokenize
from ragchat.types import RetrievedChunk


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


def apply_reranker(
    reranker: Reranker, query: str, candidates: Sequence[RetrievedChunk], top_k: int
) -> list[RetrievedChunk]:
    if not candidates:
        return []
    scores = reranker.score(query, [c.chunk.text for c in candidates])
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i].rank))
    out = []
    for new_rank, i in enumerate(order[:top_k], start=1):
        c = candidates[i]
        out.append(
            RetrievedChunk(
                chunk=c.chunk,
                score=float(scores[i]),
                rank=new_rank,
                source=f"{c.source}+rerank",
                scores={**c.scores, "rerank": float(scores[i])},
            )
        )
    return out


class LexicalReranker:
    name = "lexical"

    def __init__(
        self,
        coverage_weight: float = 2.0,
        bigram_weight: float = 1.0,
        proximity_weight: float = 1.0,
    ) -> None:
        self.coverage_weight = coverage_weight
        self.bigram_weight = bigram_weight
        self.proximity_weight = proximity_weight

    def _score_one(self, q: list[str], idf: dict[str, float], passage: str) -> float:
        p = tokenize(passage)
        if not q or not p:
            return 0.0
        pset = set(p)
        q_unique = list(dict.fromkeys(q))
        total_idf = sum(idf[t] for t in q_unique) or 1.0
        coverage = sum(idf[t] for t in q_unique if t in pset) / total_idf

        q_bigrams = set(itertools.pairwise(q))
        p_bigrams = set(itertools.pairwise(p))
        bigram = len(q_bigrams & p_bigrams) / len(q_bigrams) if q_bigrams else 0.0

        # Proximity: shortest window containing every matched query term (1 = adjacent).
        positions = {t: [i for i, tok in enumerate(p) if tok == t] for t in q_unique if t in pset}
        proximity = 0.0
        if len(positions) >= 2:
            events = sorted((i, t) for t, idx in positions.items() for i in idx)
            need, best, left = len(positions), math.inf, 0
            have: dict[str, int] = {}
            for pos, term in events:
                have[term] = have.get(term, 0) + 1
                while len(have) == need:
                    best = min(best, pos - events[left][0] + 1)
                    lt = events[left][1]
                    have[lt] -= 1
                    if have[lt] == 0:
                        del have[lt]
                    left += 1
            proximity = need / best if best < math.inf else 0.0
        elif len(positions) == 1:
            proximity = 0.5

        # Mild length penalty so a long chunk does not win purely by containing every word.
        length_pen = 1.0 / (1.0 + math.log1p(max(0, len(p) - 150) / 150))
        return (
            self.coverage_weight * coverage
            + self.bigram_weight * bigram
            + self.proximity_weight * proximity
        ) * length_pen

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        q = tokenize(query)
        # IDF over the candidate set: terms that every candidate shares carry less weight.
        n = len(passages)
        sets = [set(tokenize(p)) for p in passages]
        idf = {t: math.log(1 + (n + 1) / (1 + sum(t in s for s in sets))) for t in set(q)}
        return [self._score_one(q, idf, p) for p in passages]


class SentenceReranker:
    """Rerank a chunk by its *best sentence* rather than its average meaning.

    A chunk embedding blurs several topics together; the sentence that actually answers the
    question can be outvoted by its neighbours. Scoring each sentence separately with the
    same embedder (a cheap form of late interaction) and blending in the first-stage rank
    recovers those cases without a cross-encoder.
    """

    name = "sentence"

    def __init__(self, embedder: object, weight: float = 0.5) -> None:
        self.embedder = embedder
        self.weight = weight

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        import numpy as np

        from ragchat.text import split_sentences

        if not passages:
            return []
        enc = self.embedder.encode  # type: ignore[attr-defined]
        q = enc([query], is_query=True)[0]
        per_passage = [split_sentences(p) or [p] for p in passages]
        flat = [s for ss in per_passage for s in ss]
        vecs = enc(flat)
        sims = vecs @ q
        out, i = [], 0
        n = len(passages)
        for rank, ss in enumerate(per_passage):
            best = float(np.max(sims[i : i + len(ss)]))
            i += len(ss)
            prior = 1.0 - rank / max(1, n)  # first-stage order, 1 → 0
            out.append(self.weight * best + (1 - self.weight) * prior)
        return out


class CrossEncoderReranker:
    def __init__(
        self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str | None = None
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.model: Any = CrossEncoder(model_name, device=device)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.predict([(query, p) for p in passages])]


RERANKERS = ("none", "sentence", "lexical", "cross-encoder", "auto")


def make_reranker(
    kind: str, model_name: str | None = None, embedder: object | None = None
) -> Reranker | None:
    """``kind`` is one of :data:`RERANKERS`. ``sentence`` needs the pipeline's ``embedder``."""
    if kind == "none":
        return None
    if kind == "lexical":
        return LexicalReranker()
    if kind == "sentence":
        if embedder is None:
            raise ValueError("the sentence reranker needs an embedder")
        return SentenceReranker(embedder)
    if kind in ("cross-encoder", "auto"):
        try:
            return CrossEncoderReranker(model_name or "cross-encoder/ms-marco-MiniLM-L-6-v2")
        except Exception:
            if kind == "auto":
                return LexicalReranker()
            raise
    raise ValueError(f"Unknown reranker {kind!r}")
