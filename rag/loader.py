"""
rag/loader.py – Document loading for PDF and plain-text files.

Responsibilities:
  - Accept a file-like object (from Streamlit's uploader) or a Path.
  - Return a list of LangChain Document objects, one per page.
  - Attach metadata: source filename and page number (1-indexed).
  - Surface clear, structured errors for every failure mode so the UI
    can display them without crashing.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


@dataclass
class LoadResult:
    """Return value from load_file; separates success data from errors."""

    documents: list[Document] = field(default_factory=list)
    page_count: int = 0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def load_file(
    source: Union[io.BytesIO, Path],
    filename: str,
) -> LoadResult:
    """
    Load a PDF or .txt file and return a LoadResult.

    Parameters
    ----------
    source:
        Either a BytesIO (from Streamlit uploader) or a filesystem Path.
    filename:
        Original filename, used for metadata and error messages.

    Returns
    -------
    LoadResult with .documents populated on success or .error set on failure.
    """
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        return _load_pdf(source, filename)
    elif ext == ".txt":
        return _load_txt(source, filename)
    else:
        return LoadResult(error=f"Unsupported file type '{ext}'. Upload a PDF or .txt file.")


# ── PDF ────────────────────────────────────────────────────────────────────

def _load_pdf(source: Union[io.BytesIO, Path], filename: str) -> LoadResult:
    """Parse a PDF with pypdf, one Document per page."""
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError:
        return LoadResult(error="pypdf is not installed. Run: pip install pypdf")

    # Normalise to a file-like object so pypdf can seek.
    if isinstance(source, Path):
        try:
            raw = source.read_bytes()
        except OSError as exc:
            return LoadResult(error=f"Cannot read '{filename}': {exc}")
        file_obj: io.BytesIO = io.BytesIO(raw)
    else:
        source.seek(0)
        file_obj = source

    # Size guard – pypdf will OOM on multi-hundred-MB files.
    file_obj.seek(0, io.SEEK_END)
    size_mb = file_obj.tell() / (1024 * 1024)
    file_obj.seek(0)

    from config import MAX_FILE_SIZE_MB
    if size_mb > MAX_FILE_SIZE_MB:
        return LoadResult(
            error=f"'{filename}' is {size_mb:.1f} MB, which exceeds the {MAX_FILE_SIZE_MB} MB limit."
        )

    try:
        reader = PdfReader(file_obj)
    except PdfReadError as exc:
        return LoadResult(error=f"Could not parse '{filename}' as a PDF: {exc}")
    except Exception as exc:  # noqa: BLE001
        return LoadResult(error=f"Unexpected error reading '{filename}': {exc}")

    if len(reader.pages) == 0:
        return LoadResult(error=f"'{filename}' has no pages.")

    documents: list[Document] = []
    empty_pages: list[int] = []

    for page_num, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not extract text from page %d of %s: %s", page_num, filename, exc)
            text = ""

        text = text.strip()
        if not text:
            empty_pages.append(page_num)
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={"source": filename, "page": page_num},
            )
        )

    if not documents:
        hint = (
            " It may be a scanned image-only PDF. "
            "Consider running OCR (e.g. ocrmypdf) first."
            if empty_pages
            else ""
        )
        return LoadResult(error=f"No extractable text found in '{filename}'.{hint}")

    if empty_pages:
        logger.info(
            "%s: %d pages had no extractable text (possibly scanned): %s",
            filename,
            len(empty_pages),
            empty_pages[:10],
        )

    return LoadResult(documents=documents, page_count=len(reader.pages))


# ── Plain text ─────────────────────────────────────────────────────────────

def _load_txt(source: Union[io.BytesIO, Path], filename: str) -> LoadResult:
    """Load a plain-text file as a single Document."""
    try:
        if isinstance(source, Path):
            text = source.read_text(encoding="utf-8", errors="replace")
        else:
            source.seek(0)
            text = source.read().decode("utf-8", errors="replace")
    except OSError as exc:
        return LoadResult(error=f"Cannot read '{filename}': {exc}")

    text = text.strip()
    if not text:
        return LoadResult(error=f"'{filename}' is empty.")

    return LoadResult(
        documents=[
            Document(
                page_content=text,
                metadata={"source": filename, "page": 1},
            )
        ],
        page_count=1,
    )
