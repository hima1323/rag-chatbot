"""Prompt construction and citation handling."""

from __future__ import annotations

import re
from collections.abc import Sequence

from ragchat.types import RetrievedChunk

SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions using ONLY the numbered sources "
    "provided. Cite every factual claim with the source number in square brackets, for "
    "example [1] or [2][3]. If the sources do not contain the answer, say "
    '"I couldn\'t find that in the documents." and do not guess. Be concise.'
)

NO_ANSWER = "I couldn't find that in the documents."

_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def format_context(contexts: Sequence[RetrievedChunk], max_chars_per_source: int = 1800) -> str:
    blocks = []
    for i, rc in enumerate(contexts, start=1):
        text = rc.chunk.text
        if len(text) > max_chars_per_source:
            text = text[:max_chars_per_source].rsplit(" ", 1)[0] + " …"
        blocks.append(f"[{i}] ({rc.chunk.citation})\n{text}")
    return "\n\n".join(blocks)


def build_messages(
    question: str, contexts: Sequence[RetrievedChunk], history: Sequence[tuple[str, str]] = ()
) -> list[dict[str, str]]:
    """Chat messages for an instruction-tuned LLM. Only the last few turns are kept."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user, assistant in list(history)[-3:]:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": assistant})
    messages.append(
        {
            "role": "user",
            "content": f"Sources:\n{format_context(contexts)}\n\nQuestion: {question}\n"
            "Answer with citations:",
        }
    )
    return messages


def extract_citations(answer: str, n_sources: int) -> list[int]:
    """Source numbers cited in ``answer`` (1-based, in order of first use, valid only)."""
    seen: list[int] = []
    for match in _CITE_RE.finditer(answer):
        for part in match.group(1).split(","):
            n = int(part.strip())
            if 1 <= n <= n_sources and n not in seen:
                seen.append(n)
    return seen


def strip_invalid_citations(answer: str, n_sources: int) -> str:
    """Remove citation markers that point to sources that do not exist (LLM hallucinations)."""

    def fix(m: re.Match[str]) -> str:
        valid = [p.strip() for p in m.group(1).split(",") if 1 <= int(p.strip()) <= n_sources]
        return f"[{', '.join(valid)}]" if valid else ""

    return re.sub(r"\s+([.,;:])", r"\1", _CITE_RE.sub(fix, answer)).strip()
