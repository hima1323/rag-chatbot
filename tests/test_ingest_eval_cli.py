import json
from pathlib import Path

import pytest
from conftest import SAMPLE_DOCS

from ragchat import RAGPipeline
from ragchat.cli import main
from ragchat.evaluation import (
    QAItem,
    answer_matches,
    evaluate,
    faithfulness,
    lexical_support,
    load_qa,
    markdown_table,
)
from ragchat.ingest import discover, load_bytes, load_many
from ragchat.pipeline import Answer
from ragchat.types import Chunk, RetrievedChunk

ROOT = Path(__file__).resolve().parents[1]


def test_loads_sample_pdfs_with_page_numbers() -> None:
    pages = load_many([SAMPLE_DOCS])
    docs = {p.doc_id for p in pages}
    assert docs == {"northwind_handbook.pdf", "solar_system_guide.pdf", "transformers_primer.pdf"}
    first = next(p for p in pages if p.doc_id == "northwind_handbook.pdf" and p.page == 1)
    assert first.text.startswith("Northwind Robotics Employee Handbook")


def test_text_files_split_on_form_feed() -> None:
    pages = load_bytes(b"page one text\fpage two text", "notes.txt")
    assert [(p.page, p.text) for p in pages] == [(1, "page one text"), (2, "page two text")]
    with pytest.raises(ValueError):
        load_bytes(b"x", "image.png")


def test_discover_filters_types(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("hello")
    (tmp_path / "b.png").write_bytes(b"x")
    assert [p.name for p in discover([tmp_path, tmp_path / "b.png"])] == ["a.md"]


def test_answer_matching_and_support() -> None:
    assert answer_matches("It lasts Six Months.", ["six months"])
    assert answer_matches("call 4357", ["one hour|4357"])
    assert not answer_matches("two weeks", ["six months"])
    assert lexical_support("Ganymede is the largest moon [1].", "Ganymede is the largest moon.")
    assert not lexical_support("Titan has lakes of methane.", "Ganymede is the largest moon.")


def test_faithfulness_counts_uncited_as_unsupported() -> None:
    rc = RetrievedChunk(Chunk("d::0", "d.pdf", "Ganymede is the largest moon.", 1, 1), 1.0, 1)
    ans = Answer("q", "Ganymede is the largest moon [1]. Titan is bigger.", [rc], [1])
    assert faithfulness(ans) == 0.5


def test_qa_files_are_valid() -> None:
    for name in ("qa.jsonl", "qa_paraphrase.jsonl"):
        items = load_qa(ROOT / "eval" / name)
        assert len({i.id for i in items}) == len(items)
        assert all((i.doc is None) == (i.page is None) for i in items)


def test_evaluate_on_tiny_set(sample_pipeline: RAGPipeline) -> None:
    items = [
        QAItem(
            "a",
            "Which moon is the largest in the Solar System?",
            "solar_system_guide.pdf",
            3,
            ["Ganymede"],
        ),
        QAItem("b", "What is the capital of Australia?", None, None, []),
    ]
    rep = evaluate(sample_pipeline, items, "tiny")
    assert rep.metrics["hit@1"] == 1.0 and rep.metrics["answer_acc"] == 1.0
    assert rep.metrics["abstain_acc"] == 1.0
    assert "| tiny |" in markdown_table([rep], ["hit@1", "latency_ms_p50"])


def test_cli_index_ask_and_eval(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    idx = tmp_path / "idx"
    assert main(["index", str(SAMPLE_DOCS), "--index", str(idx)]) == 0
    assert main(["ask", "How tall is Olympus Mons?", "--index", str(idx), "--json"]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out[out.index("{") :])
    assert "22 kilometres" in payload["answer"]
    assert payload["sources"][0]["doc"] == "solar_system_guide.pdf"
    small = tmp_path / "qa.jsonl"
    small.write_text((ROOT / "eval" / "qa.jsonl").read_text().splitlines()[0] + "\n")
    assert (
        main(
            ["eval", "--docs", str(SAMPLE_DOCS), "--qa", str(small), "--out", str(tmp_path / "res")]
        )
        == 0
    )
    assert (tmp_path / "res" / "offline.md").exists()


def test_cli_ask_without_index(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["ask", "x", "--index", str(tmp_path / "missing")])
