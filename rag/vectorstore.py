"""
rag/vectorstore.py – ChromaDB vector store management.

Handles:
  - Creating / opening a persistent ChromaDB collection.
  - Adding chunks while skipping already-indexed files (deduplication).
  - Similarity search with a relevance-score threshold.
  - Clearing the entire collection.

The embedding model is loaded once per process via a module-level cached
instance (Streamlit's st.cache_resource wraps get_embedding_model in app.py).
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

import config

logger = logging.getLogger(__name__)


# ── Embedding model ────────────────────────────────────────────────────────

def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Return a HuggingFaceEmbeddings instance for all-MiniLM-L6-v2.

    The model is downloaded on first call and cached locally by the
    sentence-transformers library. Streamlit wraps this with
    st.cache_resource so it is shared across reruns.
    """
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},  # cosine similarity
    )


# ── Vector store ───────────────────────────────────────────────────────────

def get_vectorstore(embeddings: HuggingFaceEmbeddings) -> Chroma:
    """
    Open (or create) the persistent ChromaDB collection.

    The collection is stored on disk at config.CHROMA_DIR so documents
    survive app restarts.
    """
    return Chroma(
        collection_name=config.CHROMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR),
    )


# ── Deduplication ──────────────────────────────────────────────────────────

def get_indexed_filenames(vectorstore: Chroma) -> set[str]:
    """
    Return the set of filenames already present in the vector store.

    Uses ChromaDB's metadata filter to avoid scanning embeddings.
    """
    try:
        result = vectorstore.get(include=["metadatas"])
        return {m["source"] for m in result["metadatas"] if "source" in m}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read existing metadata: %s", exc)
        return set()


def add_chunks(
    vectorstore: Chroma,
    chunks: list[Document],
    filename: str,
) -> int:
    """
    Add chunks from *filename* to the vector store.

    Skips addition entirely if the filename is already indexed.

    Parameters
    ----------
    vectorstore:
        Open Chroma instance.
    chunks:
        Pre-chunked Documents all belonging to *filename*.
    filename:
        Name used for deduplication check.

    Returns
    -------
    Number of chunks added (0 if the file was already indexed).
    """
    already_indexed = get_indexed_filenames(vectorstore)
    if filename in already_indexed:
        logger.info("'%s' is already in the vector store – skipping.", filename)
        return 0

    if not chunks:
        logger.warning("No chunks to add for '%s'.", filename)
        return 0

    vectorstore.add_documents(chunks)
    logger.info("Added %d chunks for '%s'.", len(chunks), filename)
    return len(chunks)


# ── Retrieval ──────────────────────────────────────────────────────────────

def similarity_search(
    vectorstore: Chroma,
    query: str,
    k: int = config.DEFAULT_K,
    score_threshold: float = config.RELEVANCE_SCORE_THRESHOLD,
) -> list[tuple[Document, float]]:
    """
    Retrieve the top-k chunks most similar to *query*.

    Parameters
    ----------
    vectorstore:
        Open Chroma instance.
    query:
        The (possibly rewritten) user question.
    k:
        Maximum number of chunks to return.
    score_threshold:
        Minimum cosine similarity. Chunks below this are discarded.

    Returns
    -------
    List of (Document, score) tuples, highest score first.
    """
    results: list[tuple[Document, float]] = (
        vectorstore.similarity_search_with_relevance_scores(query, k=k)
    )
    filtered = [(doc, score) for doc, score in results if score >= score_threshold]
    logger.debug(
        "Query retrieved %d/%d chunks above threshold %.2f.",
        len(filtered),
        len(results),
        score_threshold,
    )
    return filtered


# ── Maintenance ────────────────────────────────────────────────────────────

def clear_vectorstore(vectorstore: Chroma) -> None:
    """
    Delete all documents from the collection.

    ChromaDB does not expose a one-shot "drop collection" on the
    LangChain wrapper, so we fetch all IDs and delete them in bulk.
    """
    try:
        ids = vectorstore.get()["ids"]
        if ids:
            vectorstore.delete(ids=ids)
            logger.info("Deleted %d documents from the vector store.", len(ids))
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to clear vector store: %s", exc)
        raise


def get_collection_stats(vectorstore: Chroma) -> dict[str, Any]:
    """
    Return basic stats about the current collection for sidebar display.

    Returns a dict with 'total_chunks' and 'files' (list of unique sources).
    """
    try:
        result = vectorstore.get(include=["metadatas"])
        metadatas = result["metadatas"]
        files = sorted({m.get("source", "unknown") for m in metadatas})
        return {"total_chunks": len(metadatas), "files": files}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read collection stats: %s", exc)
        return {"total_chunks": 0, "files": []}
