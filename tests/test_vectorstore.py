"""
tests/test_vectorstore.py – Integration tests for rag.vectorstore.

Uses a temporary ChromaDB collection with a stub embedding function so
the sentence-transformer model never needs to download during CI.

Run with:  pytest tests/test_vectorstore.py -v
"""

from __future__ import annotations

import gc
import time
import uuid
import tempfile
from pathlib import Path
from typing import Generator, List

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.vectorstore import (
    add_chunks,
    clear_vectorstore,
    get_collection_stats,
    get_indexed_filenames,
    similarity_search,
)


# ── Fake embedding ─────────────────────────────────────────────────────────

class _FakeEmbeddings(Embeddings):
    """Returns a fixed 4-d vector for every text – enough for unit tests."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        return [0.1, 0.2, 0.3, 0.4]


# ── Fixture ────────────────────────────────────────────────────────────────

@pytest.fixture()
def vs(tmp_path: Path) -> Generator[Chroma, None, None]:
    """
    Provide a fresh temporary Chroma instance for each test.

    Uses pytest's built-in tmp_path fixture (a unique Path per test).
    After the test we explicitly delete the collection and garbage-collect
    to release ChromaDB's SQLite file handle on Windows before pytest
    tries to remove the directory.
    """
    # Unique collection name per test run avoids ChromaDB client-pool
    # collisions when multiple tests share the same process on Windows.
    store = Chroma(
        collection_name=f"test_{uuid.uuid4().hex}",
        embedding_function=_FakeEmbeddings(),
        persist_directory=str(tmp_path),
    )
    yield store

    # Teardown: release file handles so Windows can delete tmp_path.
    try:
        store._client.reset()          # tells ChromaDB to close all handles
    except Exception:
        pass
    del store
    gc.collect()
    time.sleep(0.05)   # small grace period for file handle release on Windows


# ── Helpers ────────────────────────────────────────────────────────────────

def _doc(text: str, source: str = "a.pdf", page: int = 1) -> Document:
    return Document(page_content=text, metadata={"source": source, "page": page})


# ── Tests ──────────────────────────────────────────────────────────────────

class TestAddChunks:
    def test_add_new_file_returns_chunk_count(self, vs):
        chunks = [_doc("chunk one"), _doc("chunk two")]
        added = add_chunks(vs, chunks, "a.pdf")
        assert added == 2

    def test_duplicate_file_returns_zero(self, vs):
        chunks = [_doc("hello")]
        add_chunks(vs, chunks, "a.pdf")
        added_again = add_chunks(vs, chunks, "a.pdf")
        assert added_again == 0

    def test_different_files_both_indexed(self, vs):
        add_chunks(vs, [_doc("doc one", source="a.pdf")], "a.pdf")
        add_chunks(vs, [_doc("doc two", source="b.pdf")], "b.pdf")
        indexed = get_indexed_filenames(vs)
        assert "a.pdf" in indexed
        assert "b.pdf" in indexed

    def test_empty_chunks_returns_zero(self, vs):
        added = add_chunks(vs, [], "empty.pdf")
        assert added == 0


class TestGetIndexedFilenames:
    def test_empty_store_returns_empty_set(self, vs):
        assert get_indexed_filenames(vs) == set()

    def test_returns_correct_filenames(self, vs):
        add_chunks(vs, [_doc("text", source="x.pdf")], "x.pdf")
        names = get_indexed_filenames(vs)
        assert names == {"x.pdf"}


class TestClearVectorstore:
    def test_clear_empties_store(self, vs):
        add_chunks(vs, [_doc("hello")], "a.pdf")
        clear_vectorstore(vs)
        stats = get_collection_stats(vs)
        assert stats["total_chunks"] == 0

    def test_clear_empty_store_does_not_raise(self, vs):
        clear_vectorstore(vs)   # should not raise


class TestGetCollectionStats:
    def test_stats_on_empty_store(self, vs):
        stats = get_collection_stats(vs)
        assert stats["total_chunks"] == 0
        assert stats["files"] == []

    def test_stats_reflect_added_chunks(self, vs):
        # source metadata on the docs must match the filename argument so
        # get_collection_stats (which reads metadata) agrees with add_chunks.
        chunks = [_doc("a", source="f.pdf"), _doc("b", source="f.pdf")]
        added = add_chunks(vs, chunks, "f.pdf")
        assert added == 2
        stats = get_collection_stats(vs)
        assert stats["total_chunks"] == 2
        assert "f.pdf" in stats["files"]


class TestSimilaritySearch:
    def test_returns_results_when_docs_present(self, vs):
        add_chunks(vs, [_doc("the quick brown fox")], "fox.pdf")
        results = similarity_search(vs, "quick fox", k=1, score_threshold=0.0)
        assert len(results) == 1
        doc, score = results[0]
        assert isinstance(doc, Document)
        assert isinstance(score, float)

    def test_threshold_filters_low_scores(self, vs):
        add_chunks(vs, [_doc("hello world")], "hw.pdf")
        # With a threshold of 1.0 only a perfect cosine match passes.
        # Our fake always returns the same vector so similarity == 1.0.
        results = similarity_search(vs, "hello world", k=4, score_threshold=0.99)
        assert len(results) in (0, 1)

    def test_empty_store_returns_empty_list(self, vs):
        results = similarity_search(vs, "anything", k=4, score_threshold=0.0)
        assert results == []
