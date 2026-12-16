"""Small, dependency-free text utilities: normalisation, tokenisation, sentence splitting."""

from __future__ import annotations

import re
import unicodedata

# A compact English stop-word list. Kept short on purpose: BM25's IDF already
# down-weights common words, so this only removes words that carry no meaning at all.
STOPWORDS = frozenset(
    "a an and am any are as at be been but by can could did do does for from get got had "
    "has have how i i'm if in into is it its many may me might much my no not of on or "
    "our should so such than that the their them then there these they this to us was we "
    "were what when where which who whom why will with would you your yours".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:['.-][a-z0-9]+)*")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")
_WS_RE = re.compile(r"[ \t\u00a0]+")
_PAGE_NUM_RE = re.compile(r"^(?:page\s+)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?$", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Normalise text extracted from a PDF.

    * NFKC normalisation (turns ligatures such as "ﬁ" into "fi"),
    * re-joins words hyphenated across line breaks,
    * collapses runs of spaces while keeping paragraph breaks,
    * drops lines that are only a page number ("7", "Page 7", "7 of 12").
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = _WS_RE.sub(" ", text)
    lines = [ln.strip() for ln in text.split("\n")]
    lines = ["" if _PAGE_NUM_RE.match(ln) else ln for ln in lines]
    out: list[str] = []
    for ln in lines:
        if ln:
            out.append(ln)
        elif out and out[-1] != "":
            out.append("")
    # Join soft-wrapped lines inside a paragraph. A blank line always ends a paragraph; so does
    # a line much shorter than the page's typical line (a heading or the end of a paragraph),
    # because many PDFs (pypdf output included) have no blank lines between paragraphs.
    widths = sorted(len(ln) for ln in out if ln)
    typical = widths[int(0.8 * (len(widths) - 1))] if widths else 0
    paras: list[str] = []
    buf: list[str] = []
    for ln in out:
        if ln == "":
            if buf:
                paras.append(" ".join(buf))
                buf = []
            continue
        short = typical >= 40 and len(ln) < 0.6 * typical
        if short and buf and not ln.endswith((".", "!", "?", ":", ";", ",")):
            # A short line without closing punctuation is almost always a heading.
            paras.append(" ".join(buf))
            buf = []
        buf.append(ln)
        if short:
            paras.append(" ".join(buf))
            buf = []
    if buf:
        paras.append(" ".join(buf))
    return "\n\n".join(paras).strip()


_DOUBLE_END = re.compile(r"([bdfgmnprt])\1$")


def _stem(token: str) -> str:
    """A tiny suffix stripper (roughly Porter step 1) so 'policies' matches 'policy' and
    'submitted' matches 'submit'. Deliberately conservative: it only has to make the same
    word in different forms meet, not produce dictionary roots."""
    if len(token) <= 3 or not token.isalpha():
        token = token[:-2] if token.endswith("'s") else token
        if len(token) <= 3 or not token.isalpha():
            return token
    for suffix, repl in (
        ("ies", "y"),
        ("ied", "y"),
        ("sses", "ss"),
        ("ing", ""),
        ("edly", ""),
        ("ed", ""),
        ("ly", ""),
        ("es", "e"),
        ("s", ""),
    ):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "s" and token.endswith(("ss", "us", "is")):
                return token
            stem = token[: len(token) - len(suffix)] + repl
            if suffix in ("ing", "ed", "edly"):
                stem = _DOUBLE_END.sub(r"\1", stem)  # submitt -> submit, plann -> plan
                if stem.endswith("at") or stem.endswith("iv"):
                    stem += "e"  # motivat -> motivate, giv -> give
            if stem.endswith("e") and suffix == "es" and stem[-2:-1] in "sxz":
                stem = stem[:-1]  # boxes -> box
            return stem
    return token


def tokenize(text: str, *, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Lower-case word tokens, optionally without stop-words and lightly stemmed."""
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stem:
        tokens = [_stem(t) for t in tokens]
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, respecting paragraph breaks."""
    sentences: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        parts = [s.strip() for s in _SENT_RE.split(para) if s.strip()]
        # Re-attach list numbers such as "2." that the splitter cut off from "2. Probation".
        merged: list[str] = []
        for part in parts:
            if merged and re.fullmatch(r"(?:\d+|[a-zA-Z]|[ivxIVX]+)\.", merged[-1]):
                merged[-1] = f"{merged[-1]} {part}"
            else:
                merged.append(part)
        sentences.extend(merged)
    return sentences


def is_heading(sentence: str) -> bool:
    """A short line with no closing punctuation, such as "10. Security" or a title."""
    return len(sentence.split()) <= 8 and not sentence.rstrip().endswith((".", "!", "?", ":"))


def count_tokens(text: str) -> int:
    """Approximate token count (whitespace words). Good enough for chunk budgeting."""
    return len(text.split())
