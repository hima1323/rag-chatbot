"""Chunking strategies.

Three strategies are offered because the "right" chunk depends on the documents:

``fixed``
    Sliding window of *N* words with overlap. Simple and predictable; may cut sentences.
``sentence``
    Packs whole sentences up to the budget, carrying the last sentences over as overlap.
    Never cuts a sentence, so answers quote cleanly.
``recursive``
    Splits on paragraphs first, then sentences, then words, only going finer when a piece
    is too large (the approach popularised by LangChain's ``RecursiveCharacterTextSplitter``).
    Keeps headings and short paragraphs together.

Chunks are built per document over the concatenated pages, so a chunk may span a page
break; each chunk records the first and last page it touches for citations.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import groupby, pairwise

from ragchat.text import count_tokens, split_sentences
from ragchat.types import Chunk, Page

STRATEGIES = ("fixed", "sentence", "recursive")


@dataclass(frozen=True)
class _Unit:
    """A piece of text (word, sentence or paragraph) tagged with the page it came from."""

    text: str
    page: int
    para: int = 0  # paragraph index, so chunk text can keep paragraph breaks


def _words(pages: Sequence[Page]) -> list[_Unit]:
    return [_Unit(w, p.page) for p in pages for w in p.text.split()]


def _sentences(pages: Sequence[Page]) -> list[_Unit]:
    units: list[_Unit] = []
    para_id = 0
    for p in pages:
        for par in p.text.split("\n\n"):
            for s in split_sentences(par):
                units.append(_Unit(s, p.page, para_id))
            para_id += 1
    return units


def _paragraphs(pages: Sequence[Page]) -> list[_Unit]:
    pars = [(par.strip(), p.page) for p in pages for par in p.text.split("\n\n") if par.strip()]
    return [_Unit(text, page, i) for i, (text, page) in enumerate(pars)]


def _pack(units: Sequence[_Unit], size: int, overlap: int) -> list[list[_Unit]]:
    """Greedily pack units into groups of at most ``size`` tokens with ``overlap`` carry-over."""
    groups: list[list[_Unit]] = []
    current: list[_Unit] = []
    current_len = 0
    for unit in units:
        n = count_tokens(unit.text)
        if current and current_len + n > size:
            groups.append(current)
            # Carry trailing units over as overlap (never the whole group, to guarantee progress).
            carry: list[_Unit] = []
            carry_len = 0
            for prev in reversed(current[1:]):
                m = count_tokens(prev.text)
                if carry_len + m > overlap:
                    break
                carry.insert(0, prev)
                carry_len += m
            current, current_len = carry, carry_len
        current.append(unit)
        current_len += n
    if current:
        groups.append(current)
    return groups


def _fixed(pages: Sequence[Page], size: int, overlap: int) -> list[list[_Unit]]:
    words = _words(pages)
    step = max(1, size - overlap)
    groups = []
    for start in range(0, len(words), step):
        groups.append(words[start : start + size])
        if start + size >= len(words):
            break
    return groups


def _sentence(pages: Sequence[Page], size: int, overlap: int) -> list[list[_Unit]]:
    units: list[_Unit] = []
    for s in _sentences(pages):
        # A single sentence longer than the budget is split into word windows.
        if count_tokens(s.text) > size:
            words = s.text.split()
            units.extend(
                _Unit(" ".join(words[i : i + size]), s.page, s.para)
                for i in range(0, len(words), size)
            )
        else:
            units.append(s)
    return _pack(units, size, overlap)


def _recursive(pages: Sequence[Page], size: int, overlap: int) -> list[list[_Unit]]:
    units: list[_Unit] = []
    for para in _paragraphs(pages):
        if count_tokens(para.text) <= size:
            units.append(para)
            continue
        for sent in split_sentences(para.text):
            if count_tokens(sent) <= size:
                units.append(_Unit(sent, para.page, para.para))
            else:
                words = sent.split()
                units.extend(
                    _Unit(" ".join(words[i : i + size]), para.page, para.para)
                    for i in range(0, len(words), size)
                )
    return _pack(units, size, overlap)


_STRATEGY_FUNCS: dict[str, Callable[[Sequence[Page], int, int], list[list[_Unit]]]] = {
    "fixed": _fixed,
    "sentence": _sentence,
    "recursive": _recursive,
}


def _join(units: Sequence[_Unit], strategy: str) -> str:
    if strategy == "fixed":
        return " ".join(u.text for u in units)
    out = units[0].text
    for prev, unit in pairwise(units):
        out += ("\n\n" if unit.para != prev.para else " ") + unit.text
    return out


def chunk_pages(
    pages: Sequence[Page],
    strategy: str = "sentence",
    chunk_size: int = 120,
    chunk_overlap: int = 30,
    respect_pages: bool = True,
) -> list[Chunk]:
    """Split pages into chunks with the chosen strategy.

    ``chunk_size`` and ``chunk_overlap`` are in (approximate) word tokens. With
    ``respect_pages`` (the default) a chunk never crosses a page break, so every citation
    points to exactly one page; turn it off to let context flow across pages.
    """
    if strategy not in _STRATEGY_FUNCS:
        raise ValueError(f"Unknown chunking strategy {strategy!r}; choose from {STRATEGIES}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")
    func = _STRATEGY_FUNCS[strategy]
    chunks: list[Chunk] = []
    ordered = sorted(pages, key=lambda p: (p.doc_id, p.page))
    for doc_id, group in groupby(ordered, key=lambda p: p.doc_id):
        doc_pages = list(group)
        page_groups = [[p] for p in doc_pages] if respect_pages else [doc_pages]
        unit_groups = [g for pg in page_groups for g in func(pg, chunk_size, chunk_overlap)]
        for i, units in enumerate(unit_groups):
            if not units:
                continue
            text = _join(units, strategy).strip()
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::{i:04d}",
                    doc_id=doc_id,
                    text=text,
                    page_start=min(u.page for u in units),
                    page_end=max(u.page for u in units),
                    metadata={"strategy": strategy},
                )
            )
    return chunks
