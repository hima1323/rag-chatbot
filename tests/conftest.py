from __future__ import annotations

import logging
from pathlib import Path

import pytest

from ragchat import Page, RAGConfig, RAGPipeline

logging.getLogger("faiss").setLevel(logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCS = ROOT / "data" / "sample_docs"


@pytest.fixture()
def pages() -> list[Page]:
    return [
        Page(
            "policy.pdf",
            1,
            "Annual leave\n\nEmployees receive 26 days of paid annual leave. "
            "Unused days may be carried over up to five days.",
        ),
        Page(
            "policy.pdf",
            2,
            "Sick leave\n\nTell your manager before 10:00 on the first day. "
            "A doctor's note is needed after three days.",
        ),
        Page(
            "space.pdf",
            1,
            "Mars\n\nMars is red because of iron oxide on its surface. "
            "Olympus Mons is the tallest volcano in the Solar System.",
        ),
        Page(
            "space.pdf",
            2,
            "Jupiter\n\nJupiter is the largest planet. Ganymede is the largest "
            "moon in the Solar System.",
        ),
    ]


@pytest.fixture(scope="session")
def sample_pipeline() -> RAGPipeline:
    return RAGPipeline(RAGConfig()).index_paths([SAMPLE_DOCS])


@pytest.fixture(scope="session")
def lsa_pipeline() -> RAGPipeline:
    return RAGPipeline(RAGConfig(embedder="lsa", reranker="none")).index_paths([SAMPLE_DOCS])
