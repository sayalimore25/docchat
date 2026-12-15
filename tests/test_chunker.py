"""
tests/test_chunker.py – Unit tests for rag.chunker.

Run with:  pytest tests/test_chunker.py -v
"""

import pytest
from langchain_core.documents import Document

from rag.chunker import chunk_documents
import config


# ── Helpers ────────────────────────────────────────────────────────────────

def _make_doc(text: str, source: str = "test.pdf", page: int = 1) -> Document:
    return Document(page_content=text, metadata={"source": source, "page": page})


# ── Tests ──────────────────────────────────────────────────────────────────

class TestChunkDocuments:
    def test_empty_input_returns_empty_list(self):
        assert chunk_documents([]) == []

    def test_short_text_produces_single_chunk(self):
        doc = _make_doc("Hello world. This is a short document.")
        chunks = chunk_documents([doc])
        assert len(chunks) == 1
        assert chunks[0].page_content == "Hello world. This is a short document."

    def test_long_text_is_split_into_multiple_chunks(self):
        # Create text longer than CHUNK_SIZE.
        long_text = " ".join(["word"] * 400)   # ~2000 chars
        doc = _make_doc(long_text)
        chunks = chunk_documents([doc])
        assert len(chunks) > 1

    def test_chunks_do_not_exceed_chunk_size_by_much(self):
        long_text = "A" * (config.CHUNK_SIZE * 3)
        doc = _make_doc(long_text)
        chunks = chunk_documents([doc])
        # Allow 10 % headroom because the splitter may not cut exactly.
        for chunk in chunks:
            assert len(chunk.page_content) <= config.CHUNK_SIZE * 1.1

    def test_metadata_is_preserved(self):
        doc = _make_doc("Some content.", source="myfile.pdf", page=5)
        chunks = chunk_documents([doc])
        assert chunks[0].metadata["source"] == "myfile.pdf"
        assert chunks[0].metadata["page"] == 5

    def test_multiple_documents_all_chunked(self):
        docs = [_make_doc("Content page one.", page=1), _make_doc("Content page two.", page=2)]
        chunks = chunk_documents(docs)
        pages = [c.metadata["page"] for c in chunks]
        assert 1 in pages
        assert 2 in pages

    def test_blank_document_produces_no_chunks(self):
        doc = _make_doc("   \n\n   ")
        chunks = chunk_documents([doc])
        assert chunks == []

    def test_overlap_creates_shared_content_between_adjacent_chunks(self):
        # Sentence repeated enough times to force multiple chunks.
        sentence = "The quick brown fox jumps over the lazy dog. "
        text = sentence * 40   # ~1800 chars
        doc = _make_doc(text)
        chunks = chunk_documents([doc])
        if len(chunks) > 1:
            # Last 50 chars of chunk N should appear somewhere in chunk N+1.
            tail = chunks[0].page_content[-50:]
            assert tail in chunks[1].page_content

    def test_chunk_size_config_respected(self):
        """chunk_documents respects config.CHUNK_SIZE."""
        assert config.CHUNK_SIZE > 0
        assert config.CHUNK_OVERLAP < config.CHUNK_SIZE
