"""The end-to-end RAG pipeline: ingest → chunk → index → retrieve → rerank → generate."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ragchat.chunking import chunk_pages
from ragchat.config import ABSTAIN_DEFAULTS, RAGConfig
from ragchat.embeddings import Embedder, LSAEmbedder, make_embedder
from ragchat.generators import ExtractiveGenerator, Generator, make_generator
from ragchat.ingest import load_bytes, load_many
from ragchat.prompts import NO_ANSWER, extract_citations, strip_invalid_citations
from ragchat.rerank import Reranker, make_reranker
from ragchat.retriever import Retriever
from ragchat.text import split_sentences, tokenize
from ragchat.types import Chunk, Page, RetrievedChunk

_FOLLOW_UP_WORDS = frozenset("it its they them this that these those he she his her there".split())


@dataclass
class Answer:
    question: str
    text: str
    contexts: list[RetrievedChunk]
    cited: list[int]  # 1-based indices into ``contexts``
    search_query: str = ""
    timings: dict[str, float] = field(default_factory=dict)
    relevance: float = 0.0
    candidates: list[RetrievedChunk] = field(default_factory=list)
    """Everything retrieved, kept even when the answer declines (``contexts`` is then empty)."""

    @property
    def found(self) -> bool:
        return self.text != NO_ANSWER

    @property
    def cited_contexts(self) -> list[RetrievedChunk]:
        return [self.contexts[i - 1] for i in self.cited]

    def sources_markdown(self) -> str:
        return "\n".join(f"[{i}] {self.contexts[i - 1].chunk.citation}" for i in self.cited)


def condense_query(question: str, history: Sequence[tuple[str, str]]) -> str:
    """Make a follow-up question self-contained for retrieval.

    "How long does it last?" after "What is the probation period?" becomes a search for both.
    Without an LLM this is a heuristic: short questions or questions with pronouns borrow the
    content words of the previous question.
    """
    if not history:
        return question
    words = set(question.lower().replace("?", " ").split())
    is_follow_up = bool(words & _FOLLOW_UP_WORDS) or len(tokenize(question)) <= 2
    if not is_follow_up:
        return question
    prev = history[-1][0]
    extra = [t for t in prev.split() if t.lower().strip("?,.") not in words]
    return f"{question} {' '.join(extra)}".strip()


class RAGPipeline:
    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        c = self.config
        self.embedder = embedder or make_embedder(c.embedder, c.embedder_model, c.lsa_dim)
        self.reranker = (
            reranker
            if reranker is not None
            else make_reranker(c.reranker, c.reranker_model, self.embedder)
        )
        self._generator = generator
        self.retriever = Retriever(self.embedder, self.reranker)
        self.pages: list[Page] = []
        self.last_relevance = 0.0

    # -- generator is loaded lazily: an LLM is the slowest thing to start -------------------
    @property
    def generator(self) -> Generator:
        if self._generator is None:
            semantic = None if isinstance(self.embedder, LSAEmbedder) else self.embedder
            self._generator = make_generator(
                self.config.generator, self.config.generator_model, semantic
            )
        return self._generator

    @property
    def chunks(self) -> list[Chunk]:
        return self.retriever.chunks

    @property
    def documents(self) -> list[str]:
        return sorted({p.doc_id for p in self.pages})

    # -- indexing ---------------------------------------------------------------------------
    def index_pages(self, pages: Sequence[Page]) -> RAGPipeline:
        # Re-indexing a document replaces its old pages.
        new_docs = {p.doc_id for p in pages}
        self.pages = [p for p in self.pages if p.doc_id not in new_docs] + list(pages)
        c = self.config
        chunks = chunk_pages(
            self.pages, c.chunk_strategy, c.chunk_size, c.chunk_overlap, c.respect_pages
        )
        self.retriever.build(chunks)
        return self

    def index_paths(self, paths: Iterable[str | Path]) -> RAGPipeline:
        return self.index_pages(load_many(paths))

    def index_files(self, files: Iterable[tuple[str, bytes]]) -> RAGPipeline:
        pages: list[Page] = []
        for name, data in files:
            pages.extend(load_bytes(data, name))
        return self.index_pages(pages)

    def remove_document(self, doc_id: str) -> RAGPipeline:
        self.pages = [p for p in self.pages if p.doc_id != doc_id]
        c = self.config
        self.retriever.build(
            chunk_pages(
                self.pages, c.chunk_strategy, c.chunk_size, c.chunk_overlap, c.respect_pages
            )
        )
        return self

    # -- querying ---------------------------------------------------------------------------
    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        c = self.config
        return self.retriever.retrieve(
            query,
            top_k=top_k or c.top_k,
            mode=c.mode,
            fetch_k=c.fetch_k,
            fusion=c.fusion,
            alpha=c.alpha,
            rerank=self.reranker is not None,
            mmr_lambda=c.mmr_lambda,
        )

    def ask(self, question: str, history: Sequence[tuple[str, str]] = ()) -> Answer:
        t0 = time.perf_counter()
        search_query = condense_query(question, history)
        contexts = self.retrieve(search_query)
        t1 = time.perf_counter()
        relevant = contexts
        self.last_relevance = self.relevance(search_query, relevant)
        threshold = self.abstain_threshold
        if threshold > 0 and self.last_relevance < threshold:
            relevant = []
        if not relevant:
            text = NO_ANSWER
        else:
            gen = self.generator
            # The extractive generator has no memory, so give it the condensed query.
            q = search_query if isinstance(gen, ExtractiveGenerator) else question
            text = strip_invalid_citations(gen.generate(q, relevant, history), len(relevant))
            text = text or NO_ANSWER
        t2 = time.perf_counter()
        return Answer(
            question=question,
            text=text,
            contexts=relevant,
            cited=extract_citations(text, len(relevant)),
            search_query=search_query,
            timings={"retrieve_s": t1 - t0, "generate_s": t2 - t1},
            relevance=self.last_relevance,
            candidates=list(contexts),
        )

    @property
    def abstain_threshold(self) -> float:
        if self.config.abstain_threshold is not None:
            return self.config.abstain_threshold
        return ABSTAIN_DEFAULTS.get(self.embedder.name.split("-")[0], 0.0)

    def relevance(self, query: str, contexts: Sequence[RetrievedChunk]) -> float:
        """Best cosine similarity between the query and any retrieved sentence.

        Used to decline questions the documents do not cover. With the LSA fallback the
        similarity is lexical, so a share of query words found is used instead.
        """
        if not contexts:
            return 0.0
        sentences = [s for rc in contexts for s in split_sentences(rc.chunk.text)]
        if not sentences:
            return 0.0
        if isinstance(self.embedder, LSAEmbedder):
            q = set(tokenize(query))
            return max(len(q & set(tokenize(s))) / max(1, len(q)) for s in sentences)
        q_vec = self.embedder.encode([query], is_query=True)[0]
        return float(np.max(self.embedder.encode(sentences) @ q_vec))

    # -- persistence ------------------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2))
        (d / "pages.json").write_text(
            json.dumps([{"doc_id": p.doc_id, "page": p.page, "text": p.text} for p in self.pages])
        )
        np.save(d / "embeddings.npy", self.retriever.embeddings)
        (d / "meta.json").write_text(
            json.dumps({"embedder": self.embedder.name, "n_chunks": len(self.chunks)})
        )
        return d

    @classmethod
    def load(cls, directory: str | Path, **kwargs: object) -> RAGPipeline:
        """Load a saved index. Chunks are rebuilt from pages (cheap and deterministic); stored
        embeddings are reused when the embedder matches, so neural models do not re-encode."""
        d = Path(directory)
        config = RAGConfig.from_dict(json.loads((d / "config.json").read_text()))
        pipe = cls(config, **kwargs)  # type: ignore[arg-type]
        pages = [Page(**p) for p in json.loads((d / "pages.json").read_text())]
        meta = json.loads((d / "meta.json").read_text())
        pipe.pages = pages
        c = pipe.config
        chunks = chunk_pages(
            pages, c.chunk_strategy, c.chunk_size, c.chunk_overlap, c.respect_pages
        )
        stored = np.load(d / "embeddings.npy")
        r = pipe.retriever
        same_embedder = meta.get("embedder") == pipe.embedder.name
        if (
            same_embedder
            and not isinstance(pipe.embedder, LSAEmbedder)
            and stored.shape[0] == len(chunks)
        ):
            r.chunks = chunks
            r.bm25.fit([ch.text for ch in chunks])
            r.embeddings = stored
            r.index.build(stored)
        else:
            r.build(chunks)
        return pipe
