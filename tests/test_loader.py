"""
tests/test_loader.py – Unit tests for rag.loader.

Run with:  pytest tests/test_loader.py -v
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from rag.loader import load_file


# ── Helpers ────────────────────────────────────────────────────────────────

def _txt_stream(content: str) -> io.BytesIO:
    return io.BytesIO(content.encode("utf-8"))


# ── Plain-text tests ───────────────────────────────────────────────────────

class TestLoadTxt:
    def test_valid_txt_loads_one_document(self):
        result = load_file(_txt_stream("Hello, world!"), "hello.txt")
        assert result.ok
        assert len(result.documents) == 1
        assert result.documents[0].page_content == "Hello, world!"

    def test_metadata_has_correct_source_and_page(self):
        result = load_file(_txt_stream("Text content"), "notes.txt")
        assert result.ok
        assert result.documents[0].metadata["source"] == "notes.txt"
        assert result.documents[0].metadata["page"] == 1

    def test_empty_txt_returns_error(self):
        result = load_file(_txt_stream("   \n\t  "), "empty.txt")
        assert not result.ok
        assert "empty" in result.error.lower()

    def test_page_count_is_one_for_txt(self):
        result = load_file(_txt_stream("Some text."), "file.txt")
        assert result.page_count == 1


# ── Unsupported format ─────────────────────────────────────────────────────

class TestUnsupportedFormat:
    def test_unsupported_extension_returns_error(self):
        result = load_file(_txt_stream("data"), "file.docx")
        assert not result.ok
        assert "unsupported" in result.error.lower()

    def test_csv_extension_returns_error(self):
        result = load_file(_txt_stream("a,b,c"), "data.csv")
        assert not result.ok


# ── PDF tests (require pypdf) ──────────────────────────────────────────────

class TestLoadPdf:
    def test_corrupted_bytes_return_error(self):
        """Garbage bytes should not crash the app."""
        result = load_file(io.BytesIO(b"not a real pdf"), "fake.pdf")
        assert not result.ok
        assert result.error is not None

    def test_empty_bytes_return_error(self):
        result = load_file(io.BytesIO(b""), "empty.pdf")
        assert not result.ok

    def test_load_result_ok_property(self):
        good = load_file(_txt_stream("content"), "f.txt")
        assert good.ok is True

        bad = load_file(io.BytesIO(b"garbage"), "f.pdf")
        assert bad.ok is False

    @pytest.mark.skipif(
        not Path("data/sample.pdf").exists(),
        reason="data/sample.pdf not present",
    )
    def test_sample_pdf_loads_successfully(self):
        result = load_file(Path("data/sample.pdf"), "sample.pdf")
        assert result.ok, result.error
        assert result.page_count >= 1
        assert len(result.documents) >= 1
        for doc in result.documents:
            assert "source" in doc.metadata
            assert "page" in doc.metadata
