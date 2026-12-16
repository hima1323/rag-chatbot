"""Load documents (PDF, Markdown, plain text) into :class:`~ragchat.types.Page` objects."""

from __future__ import annotations

import io
import logging
from collections.abc import Iterable
from pathlib import Path

from ragchat.text import clean_text
from ragchat.types import Page

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = (".pdf", ".txt", ".md")


def load_pdf_bytes(data: bytes, doc_id: str) -> list[Page]:
    """Extract one :class:`Page` per PDF page. Empty pages (scans, blank pages) are skipped."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages: list[Page] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as exc:  # pragma: no cover - depends on malformed PDFs
            log.warning("Could not read page %d of %s: %s", i, doc_id, exc)
            continue
        text = clean_text(raw)
        if text:
            pages.append(Page(doc_id=doc_id, page=i, text=text))
    if not pages:
        log.warning("%s contains no extractable text (is it a scanned PDF?)", doc_id)
    return pages


def load_text_bytes(data: bytes, doc_id: str) -> list[Page]:
    """Plain text / Markdown has no pages, so form-feed characters (if any) split pages."""
    text = data.decode("utf-8", errors="replace")
    parts = text.split("\f") if "\f" in text else [text]
    return [
        Page(doc_id=doc_id, page=i, text=cleaned)
        for i, part in enumerate(parts, start=1)
        if (cleaned := clean_text(part))
    ]


def load_bytes(data: bytes, filename: str) -> list[Page]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return load_pdf_bytes(data, filename)
    if suffix in (".txt", ".md"):
        return load_text_bytes(data, filename)
    raise ValueError(f"Unsupported file type {suffix!r}; expected one of {SUPPORTED_SUFFIXES}")


def load_path(path: str | Path) -> list[Page]:
    p = Path(path)
    return load_bytes(p.read_bytes(), p.name)


def discover(paths: Iterable[str | Path]) -> list[Path]:
    """Expand directories into the supported files they contain (sorted, recursive)."""
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            found.extend(sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED_SUFFIXES))
        elif p.suffix.lower() in SUPPORTED_SUFFIXES:
            found.append(p)
        else:
            log.warning("Skipping %s (unsupported type)", p)
    return found


def load_many(paths: Iterable[str | Path]) -> list[Page]:
    pages: list[Page] = []
    for p in discover(paths):
        pages.extend(load_path(p))
    return pages
