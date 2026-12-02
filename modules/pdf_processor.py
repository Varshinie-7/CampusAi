"""PDF text extraction and page-aware chunking."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFProcessingError(ValueError):
    """Raised when a PDF cannot be read or contains no usable text."""


@dataclass(frozen=True)
class PageText:
    source: str
    page: int
    text: str


@dataclass(frozen=True)
class DocumentChunk:
    id: str
    text: str
    source: str
    page: int


def extract_pages(pdf_bytes: bytes, source: str) -> list[PageText]:
    """Extract non-empty page text while preserving its source and page number."""
    if not pdf_bytes:
        raise PDFProcessingError("The uploaded PDF is empty.")

    try:
        reader = PdfReader(BytesIO(pdf_bytes))
    except (PdfReadError, OSError, ValueError) as error:
        raise PDFProcessingError("The uploaded file is not a readable PDF.") from error

    if reader.is_encrypted:
        raise PDFProcessingError("Password-protected PDFs are not supported.")

    pages: list[PageText] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except (PdfReadError, UnicodeDecodeError) as error:
            raise PDFProcessingError(
                f"Could not extract text from page {page_number}."
            ) from error
        if text:
            pages.append(PageText(source=source, page=page_number, text=text))

    if not pages:
        raise PDFProcessingError(
            "No extractable text was found. The PDF may be scanned or image-only."
        )
    return pages


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    normalized = " ".join(text.split())
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(normalized):
            break
        next_start = max(start + 1, end - overlap)
        next_boundary = normalized.find(" ", next_start, end)
        start = next_boundary + 1 if next_boundary > next_start else next_start
    return chunks


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Split page text into overlapping chunks without losing source metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    chunks: list[DocumentChunk] = []
    for page in pages:
        for index, text in enumerate(_split_text(page.text, chunk_size, overlap)):
            chunk_id = sha256(
                f"{page.source}:{page.page}:{index}:{text}".encode("utf-8")
            ).hexdigest()
            chunks.append(
                DocumentChunk(
                    id=chunk_id,
                    text=text,
                    source=page.source,
                    page=page.page,
                )
            )
    return chunks
