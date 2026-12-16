"""Core data types shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Page:
    """One page of extracted text from a source document (1-based page number)."""

    doc_id: str
    page: int
    text: str


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of text. A chunk never spans two documents, but may span pages."""

    chunk_id: str
    doc_id: str
    text: str
    page_start: int
    page_end: int
    metadata: dict[str, str] = field(default_factory=dict, compare=False, hash=False)

    @property
    def pages(self) -> tuple[int, ...]:
        return tuple(range(self.page_start, self.page_end + 1))

    @property
    def citation(self) -> str:
        """Human-readable location, e.g. ``handbook.pdf, p. 3`` or ``p. 3-4``."""
        if self.page_start == self.page_end:
            return f"{self.doc_id}, p. {self.page_start}"
        return f"{self.doc_id}, pp. {self.page_start}-{self.page_end}"


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk together with the score and rank it received from a retriever."""

    chunk: Chunk
    score: float
    rank: int
    source: str = ""
    scores: dict[str, float] = field(default_factory=dict, compare=False, hash=False)
