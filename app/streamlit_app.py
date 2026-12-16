"""Folio: a chat app that answers questions over your documents with page citations.

Run locally with ``streamlit run app/streamlit_app.py``. Everything runs offline: WordLlama
embeddings, hybrid BM25 + dense search, a sentence-level reranker and an extractive answerer.
If Ollama is running on this machine you can switch the answerer to a local LLM.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402


def _reload_library_if_changed() -> None:
    """Re-import ``ragchat`` when its source changes under a running server.

    Streamlit reruns this script after a ``git pull`` but keeps already-imported packages in
    memory, so a new app script can meet an old library (Streamlit Community Cloud does this
    on every push). Dropping the stale modules, and the objects cached from them, keeps the
    two in step.
    """
    files = sorted((ROOT / "src" / "ragchat").glob("*.py"))
    stamp = hashlib.sha1(b"".join(p.read_bytes() for p in files)).hexdigest()
    seen = getattr(st, "_folio_library_stamp", None)
    if seen is not None and seen != stamp:
        for name in [m for m in sys.modules if m == "ragchat" or m.startswith("ragchat.")]:
            del sys.modules[name]
        st.cache_resource.clear()
        st.cache_data.clear()
    st._folio_library_stamp = stamp  # type: ignore[attr-defined]


_reload_library_if_changed()

from ragchat import Answer, RAGConfig, RAGPipeline, RetrievedChunk  # noqa: E402
from ragchat.embeddings import make_embedder  # noqa: E402
from ragchat.evidence import claims_for, find_support  # noqa: E402
from ragchat.generators import OllamaGenerator  # noqa: E402
from ragchat.text import is_heading, tokenize  # noqa: E402

SAMPLE_DIR = ROOT / "data" / "sample_docs"
REPO_URL = "https://github.com/hima1323/rag-chatbot"
EXAMPLES = [
    "How many days of annual leave do I get?",
    "How tall is Olympus Mons?",
    "How many attention heads did the original Transformer use?",
    "What is the home-office allowance?",
]
MODES = {"Hybrid (keyword + meaning)": "hybrid", "Meaning only": "dense", "Keywords only": "bm25"}
RERANKERS = {"Sentence match": "sentence", "Off": "none", "Word overlap": "lexical"}
CHUNKERS = {"By sentence": "sentence", "By paragraph": "recursive", "Fixed windows": "fixed"}
ANSWERERS = {"Quote the documents (offline)": "extractive", "Local LLM with Ollama": "ollama"}

st.set_page_config(
    page_title="Folio · Ask your documents",
    page_icon=":material/menu_book:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
  .block-container { max-width: 980px; padding-top: 2.2rem; }
  .folio-brand { font-weight: 700; font-size: 1.35rem; letter-spacing: -0.01em; }
  .folio-brand span { color: #1F5F8B; }
  .folio-tag { color: #4A5565; margin-top: -0.2rem; }
  .folio-hero h1 { font-size: 2.1rem; letter-spacing: -0.02em; margin-bottom: 0.2rem; }
  .folio-hero p { color: #4A5565; font-size: 1.05rem; }
  .cite {
    display: inline-block; min-width: 1.35em; padding: 0 0.35em; margin: 0 0.1em;
    border-radius: 0.6em; background: #E1ECF5; color: #17476A; font-size: 0.78em;
    font-weight: 600; line-height: 1.5; text-align: center; vertical-align: 0.12em;
    cursor: help;
  }
  .src-head { font-weight: 600; font-size: 0.92rem; color: #1B2430; }
  .src-head .num {
    display: inline-block; width: 1.5em; height: 1.5em; line-height: 1.5em; margin-right: 0.4em;
    border-radius: 50%; background: #1F5F8B; color: #fff; text-align: center; font-size: 0.8em;
  }
  .src-meta { color: #5B6573; font-size: 0.8rem; }
  .src-text { font-size: 0.88rem; color: #2E3846; line-height: 1.5; margin-top: 0.35rem; }
  .src-text mark { background: #FFF1B8; color: inherit; padding: 0 0.1em; border-radius: 2px; }
  .src-text .ctx { color: #5B6573; }
  .src-text .ev {
    background: #FFF1B8; color: #1B2430; padding: 0.05em 0.15em; border-radius: 3px;
    box-decoration-break: clone; -webkit-box-decoration-break: clone;
  }
  .src-text .gap { color: #6B7480; }
  .src-text .ctx-h {
    color: #5B6573; font-size: 0.74rem; font-weight: 600; letter-spacing: 0.04em;
    text-transform: uppercase;
  }
  details.full { margin-top: 0.45rem; font-size: 0.82rem; color: #4A5565; }
  details.full summary { cursor: pointer; color: #1F5F8B; font-weight: 600; }
  details.full summary:focus-visible { outline: 2px solid #1F5F8B; outline-offset: 2px; }
  details.full .src-text { margin-top: 0.3rem; }
  /* Example questions wrap instead of being cut off with an ellipsis on narrow screens. */
  [data-testid="stButton"] button { height: auto; min-height: 2.5rem; }
  [data-testid="stButton"] button * {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
  }
  .meta-line { color: #5B6573; font-size: 0.8rem; margin-top: 0.4rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------- state
def _init_state() -> None:
    defaults: dict[str, object] = {
        "uploads": {},  # name -> bytes
        "use_samples": True,
        "messages": [],  # {"role": ..., "content": ..., "answer": Answer | None}
        "pending": None,
        "seen_uploads": set(),
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


_init_state()


@st.cache_data(show_spinner=False)
def sample_files() -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(SAMPLE_DIR.glob("*.pdf"))}


def library() -> dict[str, bytes]:
    files: dict[str, bytes] = dict(sample_files()) if st.session_state.use_samples else {}
    files.update(st.session_state.uploads)
    return files


@st.cache_resource(show_spinner=False)
def shared_embedder() -> object:
    # WordLlama ships its weights in the wheel, so this never downloads anything.
    return make_embedder("auto")


@st.cache_resource(show_spinner=False, max_entries=6)
def build_pipeline(
    config_json: str, docs_key: tuple[tuple[str, str], ...], _files: tuple[tuple[str, bytes], ...]
) -> tuple[RAGPipeline, list[str]]:
    config = RAGConfig.from_dict(json.loads(config_json))
    embedder = shared_embedder()
    pipe = RAGPipeline(config, embedder=embedder)  # type: ignore[arg-type]
    problems: list[str] = []
    for name, data in _files:
        try:
            before = len(pipe.pages)
            pipe.index_files([(name, data)])
            if len(pipe.pages) == before:
                problems.append(f"**{name}** has no selectable text. It may be a scanned image.")
        except Exception as exc:  # pypdf raises many types for broken files
            problems.append(f"**{name}** could not be read ({type(exc).__name__}).")
    return pipe, problems


@st.cache_data(show_spinner=False, max_entries=64)
def render_page(data: bytes, page: int, width: int = 1000) -> bytes | None:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return None
    pdf = pdfium.PdfDocument(data)
    if not 1 <= page <= len(pdf):
        return None
    pg = pdf[page - 1]
    image = pg.render(scale=width / pg.get_width()).to_pil()
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------- formatting
_CITE_RE = re.compile(r"\[(\d+)\]")


def answer_html(answer: Answer) -> str:
    text = html.escape(answer.text)

    def chip(m: re.Match[str]) -> str:
        i = int(m.group(1))
        title = (
            html.escape(answer.contexts[i - 1].chunk.citation) if i <= len(answer.contexts) else ""
        )
        return f'<span class="cite" title="{title}" aria-label="source {i}: {title}">{i}</span>'

    return _CITE_RE.sub(chip, text).replace("\n", "<br>")


def highlight(text: str, query: str, limit: int = 700) -> str:
    terms = set(tokenize(query))
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + " …"
    parts = re.split(r"(\W+)", text)
    out = []
    for part in parts:
        esc = html.escape(part)
        toks = tokenize(part) if part.strip() and part[0].isalnum() else []
        out.append(f"<mark>{esc}</mark>" if toks and toks[0] in terms else esc)
    return "".join(out).replace("\n\n", "<br><br>").replace("\n", " ")


def excerpt_html(text: str, claims: list[str], query: str) -> tuple[str, bool]:
    """The supporting sentence(s) with one neighbour each side; True if text was left out."""
    ex = find_support(text, claims, query)
    if not ex.support:
        return highlight(text, query, limit=320), len(text) > 320
    lo, hi = ex.window
    parts = []
    if ex.truncated_before:
        parts.append('<span class="gap">… </span>')
    for i in range(lo, hi):
        sent = html.escape(ex.sentences[i])
        if i in ex.support:
            parts.append(f'<span class="ev">{sent}</span> ')
        elif is_heading(ex.sentences[i]):
            # A section heading reads as a label above the quote, not as part of it.
            parts.append(f'<span class="ctx-h">{sent}</span><br>')
        else:
            parts.append(f'<span class="ctx">{sent}</span> ')
    if ex.truncated_after:
        parts.append('<span class="gap">…</span>')
    return "".join(parts).strip(), ex.truncated_before or ex.truncated_after


def source_card(
    rc: RetrievedChunk,
    number: int,
    query: str,
    files: dict[str, bytes],
    claims: list[str] | None = None,
) -> None:
    c = rc.chunk
    pages = f"page {c.page_start}" if c.page_start == c.page_end else f"pages {c.pages}"
    body, cut = excerpt_html(c.text, claims or [], query)
    full = (
        '<details class="full"><summary>Show the whole passage</summary>'
        f'<div class="src-text">{highlight(c.text, query)}</div></details>'
        if cut
        else ""
    )
    with st.container(border=True):
        st.markdown(
            f'<div class="src-head"><span class="num">{number}</span>{html.escape(c.doc_id)}</div>'
            f'<div class="src-meta">{pages}</div>'
            f'<div class="src-text">{body}</div>{full}',
            unsafe_allow_html=True,
        )
        data = files.get(c.doc_id)
        if data is not None and c.doc_id.lower().endswith(".pdf"):
            with st.popover(
                f"View {pages}", icon=":material/description:", use_container_width=True
            ):
                img = render_page(data, c.page_start)
                if img is None:
                    st.caption("Page preview needs the pypdfium2 package.")
                else:
                    st.image(img, caption=f"{c.doc_id}, {pages}")


def render_answer(answer: Answer, files: dict[str, bytes]) -> None:
    if answer.found:
        st.markdown(answer_html(answer), unsafe_allow_html=True)
        cited = answer.cited or list(range(1, min(2, len(answer.contexts)) + 1))
        cols = st.columns(min(len(cited), 3) or 1)
        for j, i in enumerate(cited):
            with cols[j % len(cols)]:
                source_card(
                    answer.contexts[i - 1],
                    i,
                    answer.search_query,
                    files,
                    claims_for(answer.text, i),
                )
        others = [(i, rc) for i, rc in enumerate(answer.contexts, 1) if i not in cited]
        if others:
            with st.expander(
                f"{len(others)} more passage{'s' if len(others) > 1 else ''} searched"
            ):
                for i, rc in others:
                    source_card(rc, i, answer.search_query, files)
    else:
        st.markdown(
            "**I couldn't find that in your documents.** Try using a word the document itself "
            "uses, or add the file that covers it."
        )
        if answer.candidates:
            with st.expander("Closest passages I found"):
                for i, rc in enumerate(answer.candidates[:3], 1):
                    source_card(rc, i, answer.search_query, files)
    ms = 1000 * sum(answer.timings.values())
    bits = [f"Answered in {ms:.0f} ms"]
    if answer.search_query.strip().lower() != answer.question.strip().lower():
        bits.append(f"searched for “{html.escape(answer.search_query)}”")
    st.markdown(f'<div class="meta-line">{" · ".join(bits)}</div>', unsafe_allow_html=True)


def transcript(messages: list[dict[str, object]]) -> str:
    """The conversation as Markdown, with each answer's sources listed under it."""
    lines = ["# Folio conversation", ""]
    for msg in messages:
        if msg["role"] == "user":
            lines += [f"**You:** {msg['content']}", ""]
            continue
        answer = msg["answer"]
        assert isinstance(answer, Answer)
        lines += [f"**Folio:** {answer.text}", ""]
        if answer.cited:
            lines += [f"> {line}" for line in answer.sources_markdown().splitlines()]
            lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(
        '<div class="folio-brand">Fol<span>io</span></div>'
        '<div class="folio-tag">Ask your documents. Every answer shows its page.</div>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.subheader("Library", anchor=False)
    uploaded = st.file_uploader(
        "Add documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        help="PDF, text or Markdown. Files stay in this session and are not stored.",
    )
    for f in uploaded or []:
        # Track upload ids, so a file removed below is not added back on the next rerun.
        if f.file_id not in st.session_state.seen_uploads:
            st.session_state.seen_uploads.add(f.file_id)
            st.session_state.uploads[f.name] = f.getvalue()
    st.toggle("Include the sample documents", key="use_samples")
    doc_list = st.container()  # filled in once the documents are indexed

    st.markdown("**Answering**")
    mode_label = st.radio("Search", list(MODES), index=0, label_visibility="collapsed")
    with st.expander("More settings"):
        rerank_label = st.selectbox("Rerank results by", list(RERANKERS), index=0)
        chunk_label = st.selectbox("Split documents", list(CHUNKERS), index=0)
        chunk_size = st.slider("Passage length (words)", 60, 300, 120, step=20)
        top_k = st.slider("Passages per answer", 2, 8, 4)
        decline = st.toggle(
            "Say so when the answer isn't there",
            value=True,
            help="Declines questions whose best match is weak instead of guessing.",
        )
        answerer_label = st.radio("Answer style", list(ANSWERERS), index=0)
        ollama_model = "llama3.2:3b"
        if ANSWERERS[answerer_label] == "ollama":
            ollama_model = st.text_input("Ollama model", value=ollama_model)
    if st.session_state.messages:
        st.download_button(
            "Download conversation",
            data=transcript(st.session_state.messages),
            file_name="folio-conversation.md",
            mime="text/markdown",
            icon=":material/download:",
            use_container_width=True,
        )
    if st.button("Clear conversation", icon=":material/delete_sweep:", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption(f"Free and open source, runs without any API keys. [Source code]({REPO_URL})")

answerer = ANSWERERS[answerer_label]
ollama_missing = answerer == "ollama" and not OllamaGenerator(ollama_model).is_available()
config = RAGConfig(
    mode=MODES[mode_label],
    reranker=RERANKERS[rerank_label],
    chunk_strategy=CHUNKERS[chunk_label],
    chunk_size=chunk_size,
    chunk_overlap=min(30, chunk_size // 4),
    top_k=top_k,
    abstain_threshold=None if decline else 0.0,
    generator="ollama" if answerer == "ollama" and not ollama_missing else "extractive",
    generator_model=ollama_model if answerer == "ollama" else None,
)
if ollama_missing:
    st.sidebar.warning(
        "Ollama isn't running on this machine, so answers quote the documents instead. "
        f"Install it from ollama.com and run `ollama pull {ollama_model}`."
    )
files = library()
docs_key = tuple((n, hashlib.sha1(b).hexdigest()) for n, b in files.items())
with st.spinner("Reading and indexing your documents…"):
    pipe, problems = build_pipeline(
        json.dumps(config.to_dict(), sort_keys=True), docs_key, tuple(files.items())
    )

with doc_list:
    if pipe.documents:
        for doc in pipe.documents:
            n = sum(1 for p in pipe.pages if p.doc_id == doc)
            c1, c2 = st.columns([5, 1], vertical_alignment="center")
            c1.markdown(
                f":material/description: {html.escape(doc)}  \n<span class='src-meta'>{n} page"
                f"{'s' if n != 1 else ''}</span>",
                unsafe_allow_html=True,
            )
            if doc in st.session_state.uploads and c2.button(
                ":material/close:", key=f"rm-{doc}", help=f"Remove {doc}"
            ):
                del st.session_state.uploads[doc]
                st.rerun()
    for p in problems:
        st.warning(p, icon=":material/error:")

# ----------------------------------------------------------------------------- main
has_docs = bool(pipe.chunks)
if not st.session_state.messages:
    st.markdown(
        '<div class="folio-hero"><h1>What would you like to know?</h1>'
        "<p>Ask a question in your own words. Folio searches your documents, answers from "
        "them and shows the page each part came from.</p></div>",
        unsafe_allow_html=True,
    )
    a, b, c = st.columns(3)
    a.metric("Documents", len(pipe.documents))
    b.metric("Pages", len(pipe.pages))
    c.metric("Passages indexed", len(pipe.chunks))
    if has_docs and st.session_state.use_samples:
        st.markdown("**Try one of these with the sample documents**")
        cols = st.columns(2)
        for i, q in enumerate(EXAMPLES):
            if cols[i % 2].button(q, key=f"ex-{i}", use_container_width=True):
                st.session_state.pending = q
                st.rerun()
    elif not has_docs:
        st.info(
            "Add a PDF in the sidebar, or switch the sample documents back on.",
            icon=":material/upload_file:",
        )

for msg in st.session_state.messages:
    with st.chat_message(
        msg["role"], avatar=":material/person:" if msg["role"] == "user" else ":material/menu_book:"
    ):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg["answer"], files)

prompt = st.chat_input(
    "Ask about your documents…" if has_docs else "Add a document to start",
    disabled=not has_docs,
)
question = prompt or st.session_state.pop("pending", None)
st.session_state.pending = None
if question and has_docs:
    history: list[tuple[str, str]] = []
    msgs = st.session_state.messages
    for i in range(0, len(msgs) - 1, 2):
        history.append((msgs[i]["content"], msgs[i + 1]["answer"].text))
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)
    with st.chat_message("assistant", avatar=":material/menu_book:"):
        with st.spinner("Searching your documents…"):
            answer = pipe.ask(question, history)
        render_answer(answer, files)
    msgs.append({"role": "user", "content": question, "answer": None})
    msgs.append({"role": "assistant", "content": answer.text, "answer": answer})
    st.rerun()  # redraw from history so the sidebar's download button includes this answer
