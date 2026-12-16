from pathlib import Path

import pytest

from ragchat import RAGConfig, RAGPipeline
from ragchat.generators import ExtractiveGenerator, make_generator
from ragchat.pipeline import condense_query
from ragchat.prompts import (
    NO_ANSWER,
    build_messages,
    extract_citations,
    format_context,
    strip_invalid_citations,
)
from ragchat.types import Page


class FakeLLM:
    """Stands in for an LLM: returns a canned answer and records the prompt."""

    name = "fake"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.messages: list[dict[str, str]] = []

    def generate(self, question, contexts, history=()):  # type: ignore[no-untyped-def]
        self.messages = build_messages(question, contexts, history)
        return self.reply


def test_answers_with_page_citation(sample_pipeline: RAGPipeline) -> None:
    ans = sample_pipeline.ask("How long is the probation period?")
    assert "six months" in ans.text
    assert ans.cited
    top = ans.cited_contexts[0].chunk
    assert (top.doc_id, top.page_start) == ("northwind_handbook.pdf", 1)
    assert "northwind_handbook.pdf, p. 1" in ans.sources_markdown()


def test_declines_off_topic_questions(sample_pipeline: RAGPipeline) -> None:
    ans = sample_pipeline.ask("Who won the 2022 football World Cup?")
    assert ans.text == NO_ANSWER and not ans.found and ans.cited == []


def test_follow_up_questions_use_history(sample_pipeline: RAGPipeline) -> None:
    history = [("What is the probation period?", "Six months [1].")]
    assert "probation" in condense_query("Can it be extended?", history)
    assert condense_query("What are Saturn's rings made of?", history).startswith("What are")
    ans = sample_pipeline.ask("Can it be extended?", history)
    assert "three months" in ans.text


def test_llm_path_with_fake_generator(pages: list[Page]) -> None:
    llm = FakeLLM("Staff get 26 days [1] and the moon fact [7].")
    pipe = RAGPipeline(RAGConfig(), generator=llm).index_pages(pages)
    ans = pipe.ask("How many days of annual leave?")
    assert ans.text == "Staff get 26 days [1] and the moon fact."  # [7] removed: no such source
    assert ans.cited == [1]
    system, user = llm.messages[0], llm.messages[-1]
    assert "ONLY the numbered sources" in system["content"]
    assert "[1] (policy.pdf, p. 1)" in user["content"]


def test_citation_helpers() -> None:
    assert extract_citations("A [2]. B [1, 2]. C [9].", 3) == [2, 1]
    assert strip_invalid_citations("A [9]. B [1, 9].", 2) == "A. B [1]."


def test_format_context_truncates() -> None:
    from ragchat.types import Chunk, RetrievedChunk

    rc = RetrievedChunk(Chunk("d::0", "d.pdf", "word " * 1000, 3, 3), 1.0, 1)
    out = format_context([rc], max_chars_per_source=50)
    assert out.startswith("[1] (d.pdf, p. 3)") and out.endswith("…")


def test_extractive_generator_no_context() -> None:
    assert ExtractiveGenerator().generate("q", []) == NO_ANSWER


def test_make_generator_validation() -> None:
    with pytest.raises(ValueError):
        make_generator("nope")
    assert isinstance(make_generator("extractive"), ExtractiveGenerator)


def test_index_files_replaces_and_removes(pages: list[Page]) -> None:
    pipe = RAGPipeline(RAGConfig()).index_pages(pages)
    assert pipe.documents == ["policy.pdf", "space.pdf"]
    pipe.index_files([("notes.txt", b"Saturn's rings are mostly ice.\fSecond page.")])
    pipe.index_files([("notes.txt", b"Only one new fact about Saturn's rings of ice.")])
    assert len([p for p in pipe.pages if p.doc_id == "notes.txt"]) == 1
    assert "ice" in pipe.ask("What are Saturn's rings made of?").text
    pipe.remove_document("space.pdf")
    assert pipe.documents == ["notes.txt", "policy.pdf"]


def test_save_and_load_roundtrip(tmp_path: Path, pages: list[Page]) -> None:
    pipe = RAGPipeline(RAGConfig()).index_pages(pages)
    pipe.save(tmp_path)
    loaded = RAGPipeline.load(tmp_path)
    assert [c.text for c in loaded.chunks] == [c.text for c in pipe.chunks]
    q = "Which moon is the largest?"
    assert loaded.ask(q).text == pipe.ask(q).text


def test_lsa_fallback_works(lsa_pipeline: RAGPipeline) -> None:
    assert lsa_pipeline.embedder.name.startswith("lsa")
    assert "Ganymede" in lsa_pipeline.ask("Which moon is the largest in the Solar System?").text


def test_neural_preset_fields() -> None:
    cfg = RAGConfig.neural(top_k=6)
    assert cfg.embedder == "sentence-transformers" and cfg.top_k == 6
    assert RAGConfig.from_dict({**cfg.to_dict(), "unknown": 1}) == cfg


def test_extractive_answer_keeps_what_a_pronoun_refers_to(sample_pipeline: RAGPipeline) -> None:
    text = sample_pipeline.ask("How tall is Olympus Mons?").text
    assert text.startswith("Mars is called the Red Planet")
    assert text.count("[1]") == 2  # both quoted sentences carry their citation
