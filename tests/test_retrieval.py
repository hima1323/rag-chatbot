import numpy as np
import pytest

from ragchat import Page
from ragchat.bm25 import BM25
from ragchat.chunking import chunk_pages
from ragchat.embeddings import LSAEmbedder, WordLlamaEmbedder, make_embedder
from ragchat.fusion import min_max, reciprocal_rank_fusion, weighted_fusion
from ragchat.rerank import LexicalReranker, SentenceReranker, make_reranker
from ragchat.retriever import Retriever
from ragchat.vector_index import VectorIndex


def test_bm25_prefers_rare_matching_terms() -> None:
    bm = BM25().fit(["the cat sat", "the dog sat", "a quantum computer"])
    s = bm.scores("quantum cat")
    assert s.argmax() in (0, 2)
    assert s[1] == 0
    assert (bm.scores("unseen words") == 0).all()


def test_bm25_length_normalisation() -> None:
    bm = BM25().fit(["leave policy", "leave " + "filler " * 50])
    s = bm.scores("leave")
    assert s[0] > s[1]


def test_rrf_matches_formula() -> None:
    fused = reciprocal_rank_fusion([[1, 2], [2, 3]], k=60)
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)
    assert max(fused, key=fused.get) == 2  # type: ignore[arg-type]


def test_weighted_fusion_and_min_max() -> None:
    assert min_max(np.array([2.0, 2.0])).tolist() == [0.0, 0.0]
    out = weighted_fusion({"a": np.array([0, 10.0]), "b": np.array([1.0, 0])}, {"a": 1, "b": 1})
    assert out.tolist() == [1.0, 1.0]


@pytest.mark.parametrize("use_faiss", [True, False])
def test_vector_index_backends_agree(use_faiss: bool) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 8)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    idx = VectorIndex(use_faiss=use_faiss).build(x)
    scores, ids = idx.search(x[3], 5)
    assert ids[0] == 3 and scores[0] == pytest.approx(1.0, abs=1e-5)
    assert list(scores) == sorted(scores, reverse=True)
    assert VectorIndex(use_faiss=use_faiss).search(x[0], 3)[1].size == 0


def test_lsa_embedder_shapes_and_norms() -> None:
    texts = ["annual leave days", "sick leave note", "mars volcano", "jupiter moon"]
    emb = LSAEmbedder(dim=3).fit(texts)
    v = emb.encode(texts)
    assert v.shape == (4, 3)
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)


def test_wordllama_embedder_is_semantic() -> None:
    emb = WordLlamaEmbedder()
    q, a, b = emb.encode(
        [
            "How much vacation do I get?",
            "Employees receive 26 days of paid annual leave.",
            "Jupiter is the largest planet.",
        ]
    )
    assert q @ a > q @ b


def test_make_embedder_and_reranker_validation() -> None:
    with pytest.raises(ValueError):
        make_embedder("nope")
    with pytest.raises(ValueError):
        make_reranker("nope")
    with pytest.raises(ValueError):
        make_reranker("sentence")
    assert make_reranker("none") is None


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
@pytest.mark.parametrize("fusion", ["rrf", "weighted"])
def test_retriever_modes_find_the_answer(pages: list[Page], mode: str, fusion: str) -> None:
    emb = make_embedder("auto")
    r = Retriever(emb, SentenceReranker(emb)).build(chunk_pages(pages, chunk_size=40))
    hits = r.retrieve("Which moon is the largest?", top_k=2, mode=mode, fusion=fusion)
    assert hits[0].chunk.doc_id == "space.pdf" and hits[0].chunk.page_start == 2
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_retriever_edge_cases(pages: list[Page]) -> None:
    r = Retriever(LSAEmbedder()).build(chunk_pages(pages, chunk_size=40))
    assert r.retrieve("   ") == []
    with pytest.raises(ValueError):
        r.retrieve("leave", mode="magic")
    with pytest.raises(ValueError):
        r.retrieve("leave", fusion="magic")
    assert Retriever(LSAEmbedder()).build([]).retrieve("leave") == []


def test_mmr_diversifies(pages: list[Page]) -> None:
    dup = [*pages, Page("copy.pdf", 1, pages[3].text)]
    r = Retriever(make_embedder("auto")).build(chunk_pages(dup, chunk_size=40))
    plain = r.retrieve("largest moon Ganymede", top_k=2, rerank=False)
    diverse = r.retrieve("largest moon Ganymede", top_k=2, rerank=False, mmr_lambda=0.3)
    assert plain[0].chunk.text == plain[1].chunk.text
    assert diverse[0].chunk.text != diverse[1].chunk.text


def test_lexical_reranker_rewards_coverage_and_proximity() -> None:
    rr = LexicalReranker()
    s = rr.score(
        "probation period length",
        [
            "The probation period length is six months.",
            "Probation exists. Many words later, the period. Even later, length.",
            "Unrelated text about planets.",
        ],
    )
    assert s[0] > s[1] > s[2]
