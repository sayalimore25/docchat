"""
rag/chunker.py – Splits LangChain Documents into smaller chunks.

Uses RecursiveCharacterTextSplitter with settings from config.py.
Metadata (source filename, page number) is preserved on every chunk so
the UI can cite the exact page an answer came from.
"""

from __future__ import annotations

import logging
from typing import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

logger = logging.getLogger(__name__)


def chunk_documents(documents: Sequence[Document]) -> list[Document]:
    """
    Split a list of Documents into fixed-size chunks with overlap.

    The splitter respects paragraph and sentence boundaries where possible
    before falling back to character-level splits.

    Parameters
    ----------
    documents:
        Full-page Documents produced by rag.loader.

    Returns
    -------
    List of chunk Documents, each carrying 'source' and 'page' metadata
    inherited from the parent Document.
    """
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        # Prefer splitting on paragraph → newline → sentence → word → char.
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    chunks = splitter.split_documents(list(documents))

    # Remove chunks that are blank after splitting (can happen with PDFs
    # that have lots of whitespace-only pages slipping through).
    chunks = [c for c in chunks if c.page_content.strip()]

    logger.debug(
        "Chunked %d document(s) → %d chunks (size=%d, overlap=%d)",
        len(documents),
        len(chunks),
        config.CHUNK_SIZE,
        config.CHUNK_OVERLAP,
    )
    return chunks
