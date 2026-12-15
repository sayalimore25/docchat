"""
app.py – DocChat Streamlit UI.

Layout
------
Sidebar:  file uploader, document controls, retrieval settings.
Main:     chat interface with streaming answers and collapsible sources.

All heavy objects (embedding model, vector store) are cached with
st.cache_resource so they are created once per server process.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# ROOT must be defined before anything else that uses it.
ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load .env with explicit path so it works regardless of working directory.
load_dotenv(dotenv_path=ROOT / ".env", override=True)

import config
from rag.chain import build_context, build_history_messages, generate_answer, rewrite_question
from rag.chunker import chunk_documents
from rag.loader import load_file
from rag.vectorstore import (
    add_chunks,
    clear_vectorstore,
    get_collection_stats,
    get_embedding_model,
    get_vectorstore,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Page config ────────────────────────────────────────────────────────────

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Cached resources ───────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading embedding model…")
def _get_embeddings():
    """Load the sentence-transformer model once per process."""
    return get_embedding_model()


@st.cache_resource(show_spinner="Opening vector store…")
def _get_vs(_embeddings):
    """Open (or create) the ChromaDB collection once per process."""
    return get_vectorstore(_embeddings)


# ── Session state ──────────────────────────────────────────────────────────

def _init_session() -> None:
    """Initialise all session-state keys on first run."""
    defaults: dict = {
        "chat_history": [],       # list[dict] with 'role' and 'content'
        "processed_files": {},    # filename → {page_count, chunk_count}
        "file_errors": {},        # filename → error message
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ── Sidebar ────────────────────────────────────────────────────────────────

def _render_sidebar(embeddings, vectorstore) -> tuple[int, float]:
    """
    Render the sidebar and return (k, temperature) chosen by the user.

    Also handles file uploads, "Clear chat", and "Clear documents".
    """
    with st.sidebar:
        st.title(f"{config.APP_ICON} {config.APP_TITLE}")
        st.caption("Chat with your documents using AI")
        st.divider()

        # ── File uploader ──────────────────────────────────────────────────
        st.subheader("📂 Upload Documents")
        uploaded_files = st.file_uploader(
            "PDF or TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            help=f"Max {config.MAX_FILE_SIZE_MB} MB per file.",
            label_visibility="collapsed",
        )

        if uploaded_files:
            _process_uploads(uploaded_files, embeddings, vectorstore)

        # ── Processed files table ─────────────────────────────────────────
        if st.session_state.processed_files:
            st.subheader("✅ Indexed Files")
            for fname, meta in st.session_state.processed_files.items():
                with st.expander(fname, expanded=False):
                    st.write(f"Pages: **{meta['page_count']}**")
                    st.write(f"Chunks: **{meta['chunk_count']}**")

        # ── File errors ───────────────────────────────────────────────────
        if st.session_state.file_errors:
            st.subheader("⚠️ File Errors")
            for fname, err in st.session_state.file_errors.items():
                st.error(f"**{fname}**: {err}")

        st.divider()

        # ── Retrieval settings ─────────────────────────────────────────────
        st.subheader("⚙️ Retrieval Settings")
        k = st.slider(
            "Chunks retrieved (k)",
            min_value=config.MIN_K,
            max_value=config.MAX_K,
            value=config.DEFAULT_K,
            help="Number of document excerpts sent to the LLM.",
        )
        temperature = st.slider(
            "Temperature",
            min_value=config.MIN_TEMPERATURE,
            max_value=config.MAX_TEMPERATURE,
            value=config.DEFAULT_TEMPERATURE,
            step=0.05,
            help="Higher = more creative; lower = more factual.",
        )

        st.divider()

        # ── Control buttons ────────────────────────────────────────────────
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()
        with col2:
            if st.button("🗂️ Clear Docs", use_container_width=True):
                _clear_all_documents(vectorstore)

        # ── Collection stats ───────────────────────────────────────────────
        stats = get_collection_stats(vectorstore)
        if stats["total_chunks"] > 0:
            st.caption(
                f"Vector store: **{stats['total_chunks']}** chunks "
                f"across **{len(stats['files'])}** file(s)."
            )

    return k, temperature


# ── File processing ────────────────────────────────────────────────────────

def _process_uploads(uploaded_files, embeddings, vectorstore) -> None:
    """
    Load, chunk, and index each uploaded file.

    Already-indexed files are silently skipped (deduplication happens
    inside add_chunks). Results and errors are stored in session state
    for the sidebar to display.
    """
    # Determine which files are genuinely new this run.
    already_indexed_names = set(st.session_state.processed_files.keys())

    for file in uploaded_files:
        fname = file.name

        # Skip if we already processed this file in this session.
        if fname in already_indexed_names:
            continue

        with st.spinner(f"Processing **{fname}**…"):
            # 1. Load
            result = load_file(file, fname)
            if not result.ok:
                st.session_state.file_errors[fname] = result.error
                logger.warning("Load error for %s: %s", fname, result.error)
                continue

            # 2. Chunk
            chunks = chunk_documents(result.documents)
            if not chunks:
                st.session_state.file_errors[fname] = (
                    f"No text chunks produced from '{fname}'."
                )
                continue

            # 3. Index (deduplication happens inside add_chunks)
            added = add_chunks(vectorstore, chunks, fname)

            # added == 0 means the file was already in ChromaDB from a
            # previous session; still record it in session state.
            st.session_state.processed_files[fname] = {
                "page_count": result.page_count,
                "chunk_count": len(chunks) if added > 0 else len(chunks),
            }

            if added > 0:
                st.success(
                    f"✅ **{fname}** indexed: "
                    f"{result.page_count} page(s), {added} chunk(s)."
                )
            else:
                st.info(f"ℹ️ **{fname}** was already in the vector store.")


def _clear_all_documents(vectorstore) -> None:
    """Remove all documents from ChromaDB and reset session state."""
    with st.spinner("Clearing all documents…"):
        try:
            clear_vectorstore(vectorstore)
            st.session_state.processed_files = {}
            st.session_state.file_errors = {}
            st.session_state.chat_history = []
            st.success("All documents cleared.")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to clear documents: {exc}")


# ── Chat interface ─────────────────────────────────────────────────────────

def _render_chat(embeddings, vectorstore, k: int, temperature: float) -> None:
    """Render the full chat history and the question input."""
    st.title(f"{config.APP_ICON} {config.APP_TITLE}")
    st.caption("Ask anything about your uploaded documents.")

    # Replay existing messages.
    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn["role"] == "assistant" and "sources" in turn:
                _render_sources(turn["sources"])

    # Input box.
    if prompt := st.chat_input("Ask a question about your documents…"):
        _handle_question(prompt, vectorstore, k, temperature)


def _handle_question(
    question: str,
    vectorstore,
    k: int,
    temperature: float,
) -> None:
    """
    Process a new user question end-to-end:
      1. Display the user message.
      2. Rewrite the question for retrieval.
      3. Retrieve relevant chunks.
      4. Stream the LLM answer.
      5. Display source citations.
      6. Persist the turn in session state.
    """
    # Guard: refuse to answer if no documents have been indexed.
    stats = get_collection_stats(vectorstore)
    if stats["total_chunks"] == 0:
        with st.chat_message("assistant"):
            st.warning("Please upload at least one document before asking questions.")
        return

    # 1. Show the user's message.
    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.chat_history.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        try:
            history_messages = build_history_messages(
                st.session_state.chat_history[:-1]  # exclude the question just added
            )

            # 2. Rewrite for retrieval.
            with st.spinner("Thinking…"):
                standalone_q = rewrite_question(question, history_messages)

            # 3. Retrieve.
            from rag.vectorstore import similarity_search
            docs_with_scores = similarity_search(
                vectorstore,
                standalone_q,
                k=k,
                score_threshold=config.RELEVANCE_SCORE_THRESHOLD,
            )

            context = build_context(docs_with_scores)

            # Debug info – shows retrieved chunk count in sidebar area
            if docs_with_scores:
                scores_info = ", ".join(f"{s:.2f}" for _, s in docs_with_scores)
                st.caption(f"🔍 Retrieved {len(docs_with_scores)} chunk(s) · scores: {scores_info}")

            # 4. Stream answer.
            answer_placeholder = st.empty()
            full_answer = ""

            if not context:
                full_answer = "I couldn't find this in the uploaded documents."
                answer_placeholder.markdown(full_answer)
            else:
                stream = generate_answer(
                    question=standalone_q,
                    context=context,
                    history=history_messages,
                    temperature=temperature,
                )
                for token in stream:
                    full_answer += token
                    answer_placeholder.markdown(full_answer + "▌")
                answer_placeholder.markdown(full_answer)

            # 5. Sources.
            sources = [
                {
                    "source": doc.metadata.get("source", "unknown"),
                    "page": doc.metadata.get("page", "?"),
                    "snippet": doc.page_content,
                    "score": round(score, 3),
                }
                for doc, score in docs_with_scores
            ]
            if sources:
                _render_sources(sources)

        except ValueError as exc:
            full_answer = f"⚠️ Configuration error: {exc}"
            sources = []
            st.error(full_answer)
        except RuntimeError as exc:
            full_answer = f"⚠️ {exc}"
            sources = []
            st.error(full_answer)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error handling question.")
            full_answer = f"⚠️ Unexpected error: {exc}"
            sources = []
            st.error(full_answer)

    # 6. Persist turn.
    st.session_state.chat_history.append(
        {"role": "assistant", "content": full_answer, "sources": sources}
    )


def _render_sources(sources: list[dict]) -> None:
    """Display source citations under an answer."""
    if not sources:
        return

    with st.expander(f"📚 Sources ({len(sources)} excerpt(s))", expanded=False):
        for i, src in enumerate(sources, start=1):
            st.markdown(
                f"**{i}. {src['source']}** — Page {src['page']} "
                f"*(relevance: {src.get('score', '?')})*"
            )
            st.caption(src["snippet"][:500] + ("…" if len(src["snippet"]) > 500 else ""))
            if i < len(sources):
                st.divider()


# ── Entry point ────────────────────────────────────────────────────────────

def main() -> None:
    """Bootstrap the app."""
    _init_session()
    embeddings = _get_embeddings()
    vectorstore = _get_vs(embeddings)
    k, temperature = _render_sidebar(embeddings, vectorstore)
    _render_chat(embeddings, vectorstore, k, temperature)


if __name__ == "__main__":
    main()
