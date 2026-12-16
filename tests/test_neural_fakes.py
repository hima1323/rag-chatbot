"""The neural classes, exercised with stand-in modules so CI never downloads a model."""

from __future__ import annotations

import io
import json
import sys
import types
from typing import Any

import numpy as np
import pytest

from ragchat import RAGConfig, RAGPipeline
from ragchat.embeddings import SentenceTransformerEmbedder
from ragchat.generators import HFGenerator, OllamaGenerator, make_generator
from ragchat.rerank import CrossEncoderReranker, LexicalReranker, make_reranker
from ragchat.types import Page


class _FakeST:
    def __init__(self, name: str, device: str | None = None) -> None:
        self.name = name
        self.seen: list[str] = []

    def encode(self, texts: list[str], **_: Any) -> np.ndarray:
        self.seen.extend(texts)
        vocab = ["leave", "moon", "planet", "day"]
        v = np.array([[t.lower().count(w) + 0.01 for w in vocab] for t in texts], dtype=float)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class _FakeCrossEncoder:
    def __init__(self, name: str, device: str | None = None) -> None:
        self.name = name

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [float(len(set(q.lower().split()) & set(p.lower().split()))) for q, p in pairs]


@pytest.fixture()
def fake_st(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = _FakeST  # type: ignore[attr-defined]
    mod.CrossEncoder = _FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)


def test_sentence_transformer_prefixes(fake_st: None) -> None:
    bge = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
    bge.encode(["leave policy"], is_query=True)
    bge.encode(["doc"])
    assert bge.model.seen[0].startswith("Represent this sentence")
    assert bge.model.seen[1] == "doc"
    e5 = SentenceTransformerEmbedder("intfloat/e5-small-v2")
    e5.encode(["q"], is_query=True)
    e5.encode(["d"])
    assert e5.model.seen == ["query: q", "passage: d"]


def test_neural_pipeline_end_to_end_with_fakes(fake_st: None, pages: list[Page]) -> None:
    class Echo:
        name = "echo"

        def generate(self, question: str, contexts: Any, history: Any = ()) -> str:
            return f"From the documents: {contexts[0].chunk.text.split('.')[0]} [1]."

    cfg = RAGConfig.neural()
    pipe = RAGPipeline(cfg, generator=Echo()).index_pages(pages)
    assert isinstance(pipe.reranker, CrossEncoderReranker)
    ans = pipe.ask("Which moon is the largest?")
    assert ans.cited == [1] and ans.contexts[0].chunk.doc_id == "space.pdf"
    assert pipe.abstain_threshold == 0  # the LLM decides when to decline


def test_reranker_auto_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    assert isinstance(make_reranker("auto"), LexicalReranker)
    with pytest.raises(ImportError):
        make_reranker("cross-encoder")


class _Ids(list):  # type: ignore[type-arg]
    shape = (1, 3)

    def to(self, device: str) -> _Ids:
        return self


def test_hf_generator_uses_chat_template(
    monkeypatch: pytest.MonkeyPatch, pages: list[Page]
) -> None:
    calls: dict[str, Any] = {}

    class Tok:
        @classmethod
        def from_pretrained(cls, name: str) -> Tok:
            return cls()

        def apply_chat_template(self, messages: list[dict[str, str]], **kw: Any) -> _Ids:
            calls["messages"] = messages
            return _Ids()

        def decode(self, tokens: list[int], skip_special_tokens: bool) -> str:
            calls["decoded"] = list(tokens)
            return " Twenty-six days [1]. "

    class Model:
        device = "cpu"

        @classmethod
        def from_pretrained(cls, name: str, **kw: Any) -> Model:
            calls["kw"] = kw
            return cls()

        def generate(self, inputs: Any, **kw: Any) -> list[list[int]]:
            calls["gen"] = kw
            return [[1, 2, 3, 99, 100]]

    tr = types.ModuleType("transformers")
    tr.AutoTokenizer = Tok  # type: ignore[attr-defined]
    tr.AutoModelForCausalLM = Model  # type: ignore[attr-defined]
    torch = types.ModuleType("torch")
    torch.float16, torch.float32 = "fp16", "fp32"  # type: ignore[attr-defined]
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", tr)
    monkeypatch.setitem(sys.modules, "torch", torch)

    gen = make_generator("hf", "tiny/model")
    assert isinstance(gen, HFGenerator)
    from ragchat.types import Chunk, RetrievedChunk

    ctx = [RetrievedChunk(Chunk("p::0", "policy.pdf", pages[0].text, 1, 1), 1.0, 1)]
    assert gen.generate("How much leave?", ctx) == "Twenty-six days [1]."
    assert calls["decoded"] == [99, 100]  # only the new tokens are decoded
    assert calls["gen"]["do_sample"] is False and calls["kw"]["torch_dtype"] == "fp32"
    assert calls["messages"][0]["role"] == "system"


class _Resp(io.BytesIO):
    status = 200

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *a: object) -> None:
        return None


def test_ollama_generator_posts_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def fake_urlopen(req: Any, timeout: float = 0) -> _Resp:
        if isinstance(req, str):
            return _Resp(b"{}")
        sent["url"], sent["body"] = req.full_url, json.loads(req.data)
        return _Resp(json.dumps({"message": {"content": " Six months [1]. "}}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    gen = OllamaGenerator("llama3.2:3b")
    assert gen.is_available()
    assert gen.generate("probation?", []) == "Six months [1]."
    assert sent["url"].endswith("/api/chat") and sent["body"]["stream"] is False
    assert make_generator("auto").name == "ollama:llama3.2:3b"


def test_auto_generator_falls_back_to_extractive(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*a: object, **k: object) -> None:
        raise OSError("no server")

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    monkeypatch.setitem(sys.modules, "transformers", None)
    assert not OllamaGenerator().is_available()
    assert make_generator("auto").name == "extractive"
