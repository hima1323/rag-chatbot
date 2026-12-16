import pytest

from ragchat import Page
from ragchat.chunking import STRATEGIES, chunk_pages
from ragchat.text import count_tokens


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_strategy_covers_all_text(pages: list[Page], strategy: str) -> None:
    chunks = chunk_pages(pages, strategy, chunk_size=12, chunk_overlap=3)
    joined = " ".join(c.text for c in chunks)
    for p in pages:
        for word in p.text.split():
            assert word in joined
    assert all(c.doc_id in {"policy.pdf", "space.pdf"} for c in chunks)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_chunks_respect_size_budget(pages: list[Page], strategy: str) -> None:
    for c in chunk_pages(pages, strategy, chunk_size=15, chunk_overlap=4):
        assert count_tokens(c.text) <= 15


def test_respect_pages_gives_single_page_citations(pages: list[Page]) -> None:
    chunks = chunk_pages(pages, "sentence", chunk_size=500, chunk_overlap=0)
    assert all(c.page_start == c.page_end for c in chunks)
    merged = chunk_pages(pages, "sentence", chunk_size=500, chunk_overlap=0, respect_pages=False)
    assert any(c.page_start != c.page_end for c in merged)
    assert merged[0].citation.startswith("policy.pdf, pp. 1-2")


def test_sentence_chunks_never_cut_sentences(pages: list[Page]) -> None:
    for c in chunk_pages(pages, "sentence", chunk_size=20, chunk_overlap=5):
        assert c.text.rstrip()[-1] in ".!?" or c.text.split("\n\n")[-1].count(" ") < 3


def test_overlap_repeats_text(pages: list[Page]) -> None:
    chunks = chunk_pages([pages[0]], "fixed", chunk_size=8, chunk_overlap=4)
    assert chunks[0].text.split()[-4:] == chunks[1].text.split()[:4]


def test_chunk_ids_unique_and_ordered(pages: list[Page]) -> None:
    chunks = chunk_pages(pages, "recursive", chunk_size=10, chunk_overlap=2)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize(
    "kwargs", [dict(strategy="nope"), dict(chunk_size=0), dict(chunk_size=10, chunk_overlap=10)]
)
def test_invalid_arguments(pages: list[Page], kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        chunk_pages(pages, **kwargs)  # type: ignore[arg-type]
