"""Pipeline configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

# Tuned on eval/qa.jsonl so that no answerable question is declined (see docs/evaluation.md).
# Neural embedders get 0: the LLM is instructed to say when the sources lack the answer.
ABSTAIN_DEFAULTS = {"wordllama": 0.25, "lsa": 0.34}


@dataclass
class RAGConfig:
    # Chunking
    chunk_strategy: str = "sentence"  # fixed | sentence | recursive
    chunk_size: int = 120  # words
    chunk_overlap: int = 30  # words
    respect_pages: bool = True  # chunks never cross a page break (exact citations)
    # Retrieval
    embedder: str = "auto"  # wordllama | lsa | sentence-transformers | auto
    embedder_model: str | None = None  # e.g. BAAI/bge-small-en-v1.5
    lsa_dim: int = 256
    mode: str = "hybrid"  # bm25 | dense | hybrid
    fusion: str = "rrf"  # rrf | weighted
    alpha: float = 0.5  # dense weight in fusion
    top_k: int = 4
    fetch_k: int = 30
    mmr_lambda: float | None = None  # e.g. 0.7 to diversify results
    # Reranking
    reranker: str = "sentence"  # none | sentence | lexical | cross-encoder | auto
    reranker_model: str | None = None
    # Generation
    generator: str = "extractive"  # extractive | hf | ollama | auto
    generator_model: str | None = None
    # Decline to answer when no retrieved sentence is at least this similar to the question
    # (cosine for embedding models, share of query words for LSA). None = the embedder's
    # tuned default (see ``ABSTAIN_DEFAULTS``); 0 disables declining.
    abstain_threshold: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RAGConfig:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    @classmethod
    def neural(cls, **overrides: Any) -> RAGConfig:
        """The recommended setup on a machine with a GPU (models download on first use)."""
        base = dict(
            embedder="sentence-transformers",
            embedder_model="BAAI/bge-small-en-v1.5",
            reranker="cross-encoder",
            generator="hf",
            generator_model="Qwen/Qwen2.5-1.5B-Instruct",
        )
        base.update(overrides)
        return cls(**base)  # type: ignore[arg-type]
