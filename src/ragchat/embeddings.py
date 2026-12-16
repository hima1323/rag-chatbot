"""Dense text embedders.

* :class:`SentenceTransformerEmbedder` — neural bi-encoder (default ``BAAI/bge-small-en-v1.5``),
  downloaded from the Hugging Face Hub on first use. Needs the ``neural`` extra.
* :class:`WordLlamaEmbedder` — `WordLlama <https://github.com/dleemiller/WordLlama>`_ static
  token embeddings distilled from a large language model's embedding table (256 dims,
  ~16 MB, MIT licence). The weights ship inside the PyPI wheel, so it works offline with no
  PyTorch and runs in milliseconds on a CPU. This is the default: a real pre-trained
  semantic model that deploys anywhere, including Streamlit Community Cloud.
* :class:`LSAEmbedder` — latent semantic analysis (TF-IDF followed by a truncated SVD),
  fitted on your own corpus with NumPy. No downloads, runs anywhere, and is the offline
  fallback. It captures co-occurrence ("refund" ~ "reimburse" if they appear together),
  which is weaker than a neural model but clearly better than nothing for paraphrases.

Every embedder returns L2-normalised float32 vectors, so inner product = cosine similarity.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any, ClassVar, Protocol

import numpy as np

from ragchat.text import tokenize


class Embedder(Protocol):
    name: str

    def fit(self, texts: Sequence[str]) -> Embedder: ...

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray: ...


def _normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    out: np.ndarray = (x / norms).astype(np.float32)
    return out


class LSAEmbedder:
    """TF-IDF (sublinear tf, smooth idf) + truncated SVD, all in NumPy."""

    def __init__(self, dim: int = 256) -> None:
        self.name = f"lsa-{dim}"
        self.dim = dim
        self.vocab: dict[str, int] = {}
        self.idf = np.zeros(0)
        self.components = np.zeros((0, 0))

    def _tfidf(self, texts: Sequence[str]) -> np.ndarray:
        m = np.zeros((len(texts), len(self.vocab)), dtype=np.float64)
        for i, t in enumerate(texts):
            for term, c in Counter(tokenize(t)).items():
                j = self.vocab.get(term)
                if j is not None:
                    m[i, j] = 1.0 + math.log(c)
        m *= self.idf
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        out: np.ndarray = m / norms
        return out

    def fit(self, texts: Sequence[str]) -> LSAEmbedder:
        df: Counter[str] = Counter()
        for t in texts:
            df.update(set(tokenize(t)))
        self.vocab = {term: i for i, term in enumerate(sorted(df))}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1.0 for t in sorted(df)])
        x = self._tfidf(texts)
        if x.size == 0:
            self.components = np.zeros((0, 0))
            return self
        k = max(1, min(self.dim, min(x.shape) - 1 if min(x.shape) > 1 else 1))
        # Rows of vt span the latent "topics"; projecting onto them gives the embedding.
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        self.components = vt[:k]
        return self

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if self.components.size == 0:
            return np.zeros((len(texts), 1), dtype=np.float32)
        return _normalise(self._tfidf(texts) @ self.components.T)


class WordLlamaEmbedder:
    """Static embeddings from ``wordllama`` (bundled weights, NumPy inference)."""

    def __init__(self, dim: int = 256) -> None:
        from pathlib import Path

        import wordllama
        from wordllama import WordLlama

        # The wheel bundles the weights and tokenizer config; pointing the cache at the
        # package directory makes ``load`` find them without trying to download anything.
        pkg = Path(wordllama.__file__).parent
        try:
            self.model: Any = WordLlama.load(dim=dim, cache_dir=pkg, disable_download=True)
        except FileNotFoundError:
            self.model = WordLlama.load(dim=dim)
        self.name = f"wordllama-{dim}"

    def fit(self, texts: Sequence[str]) -> WordLlamaEmbedder:
        return self

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        return _normalise(np.asarray(self.model.embed(list(texts)), dtype=np.float32))


class SentenceTransformerEmbedder:
    """Neural bi-encoder via ``sentence-transformers``.

    BGE and E5 models expect an instruction prefix on queries; this is added automatically.
    """

    QUERY_PREFIXES: ClassVar[dict[str, str]] = {
        "bge": "Represent this sentence for searching relevant passages: ",
        "e5": "query: ",
    }

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.batch_size = batch_size
        self.model: Any = SentenceTransformer(model_name, device=device)
        lower = model_name.lower()
        self.query_prefix = next((p for k, p in self.QUERY_PREFIXES.items() if k in lower), "")
        self.doc_prefix = "passage: " if "e5" in lower else ""

    def fit(self, texts: Sequence[str]) -> SentenceTransformerEmbedder:
        return self  # pre-trained; nothing to fit

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        prefix = self.query_prefix if is_query else self.doc_prefix
        vecs = self.model.encode(
            [prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)


EMBEDDERS = ("wordllama", "lsa", "sentence-transformers", "auto")


def make_embedder(kind: str, model_name: str | None = None, dim: int = 256) -> Embedder:
    """Build an embedder.

    ``kind`` is ``"wordllama"``, ``"lsa"``, ``"sentence-transformers"`` or ``"auto"``.
    ``auto`` prefers WordLlama and falls back to LSA, so it never needs a download.
    """
    if kind == "lsa":
        return LSAEmbedder(dim=dim)
    if kind == "wordllama":
        return WordLlamaEmbedder()
    if kind in ("sentence-transformers", "st"):
        return SentenceTransformerEmbedder(model_name or "BAAI/bge-small-en-v1.5")
    if kind == "auto":
        try:
            return WordLlamaEmbedder()
        except Exception:
            return LSAEmbedder(dim=dim)
    raise ValueError(f"Unknown embedder {kind!r}; choose from {EMBEDDERS}")
