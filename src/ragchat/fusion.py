"""Rank fusion for hybrid search."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], k: int = 60, weights: Sequence[float] | None = None
) -> dict[int, float]:
    """Reciprocal Rank Fusion (Cormack, Clarke & Büttcher, SIGIR 2009).

    ``score(d) = Σᵢ wᵢ / (k + rankᵢ(d))`` with 1-based ranks. RRF needs no score
    calibration between retrievers, which is why it is the default for hybrid search.
    """
    weights = weights or [1.0] * len(rankings)
    fused: dict[int, float] = {}
    for w, ranking in zip(weights, rankings, strict=True):
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + w / (k + rank)
    return fused


def min_max(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def weighted_fusion(scores: Mapping[str, np.ndarray], weights: Mapping[str, float]) -> np.ndarray:
    """Convex combination of min-max normalised scores (an alternative to RRF)."""
    total = None
    for name, s in scores.items():
        part = weights.get(name, 0.0) * min_max(np.asarray(s, dtype=float))
        total = part if total is None else total + part
    return total if total is not None else np.zeros(0)
