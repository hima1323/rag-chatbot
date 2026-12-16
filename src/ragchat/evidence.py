"""Find the sentences in a source passage that back an answer.

A retrieved passage is often 100+ words, and the sentence that actually supports the answer
can sit anywhere in it. These helpers pick out that sentence so an interface can lead with
it, show a little context around it, and keep the rest of the passage one click away.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ragchat.text import split_sentences, tokenize

_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def claims_for(answer_text: str, number: int) -> list[str]:
    """Sentences of the answer that cite source ``number``, with the markers removed."""
    claims = []
    for sentence in split_sentences(answer_text):
        cited = {int(n) for m in _CITE_RE.findall(sentence) for n in re.findall(r"\d+", m)}
        if number in cited:
            claims.append(_CITE_RE.sub("", sentence).strip())
    return claims


def _overlap(claim_terms: set[str], sentence: str) -> float:
    terms = set(tokenize(sentence))
    if not claim_terms or not terms:
        return 0.0
    return len(claim_terms & terms) / len(claim_terms)


@dataclass
class Excerpt:
    """A passage split into the supporting sentences and their neighbours."""

    sentences: list[str]
    support: set[int]
    window: tuple[int, int]

    @property
    def truncated_before(self) -> bool:
        return self.window[0] > 0

    @property
    def truncated_after(self) -> bool:
        return self.window[1] < len(self.sentences)


def find_support(
    passage: str,
    claims: list[str],
    query: str = "",
    *,
    threshold: float = 0.6,
    context: int = 1,
) -> Excerpt:
    """Locate the sentences of ``passage`` that support ``claims``.

    For each claim, the passage sentence holding the largest share of the claim's content
    words supports it, provided that share reaches ``threshold``; extractive answers match
    at 1.0, paraphrases lower. If nothing
    clears the bar, the single sentence sharing most words with the claims (or, with no
    claims, the query) is used, so there is always something to lead with.
    """
    sentences = split_sentences(passage)
    if not sentences:
        return Excerpt([], set(), (0, 0))
    support: set[int] = set()
    for claim in claims:
        terms = set(tokenize(claim))
        scores = [_overlap(terms, s) for s in sentences]
        top = max(scores)
        # Only the best match for each claim: a neighbouring sentence that happens to share
        # most of the words ("the four largest moons ... Ganymede") is context, not support.
        if top >= threshold:
            support.update(i for i, sc in enumerate(scores) if sc >= top - 1e-9)
    if not support:
        target = set(tokenize(" ".join(claims) or query))
        scores = [_overlap(target, s) for s in sentences]
        best = max(range(len(sentences)), key=lambda i: scores[i])
        if scores[best] > 0:
            support.add(best)
    if not support:
        return Excerpt(sentences, set(), (0, min(len(sentences), 2)))
    lo = max(0, min(support) - context)
    hi = min(len(sentences), max(support) + context + 1)
    return Excerpt(sentences, support, (lo, hi))
