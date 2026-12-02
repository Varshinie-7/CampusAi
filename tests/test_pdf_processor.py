from types import SimpleNamespace

import pytest
from pypdf.errors import PdfReadError

from modules import pdf_processor
from modules.pdf_processor import (
    PDFProcessingError,
    PageText,
    chunk_pages,
    extract_pages,
)


def make_text_pdf(text):
    content = f"BT /F1 12 Tf 20 80 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            b"<< /Length "
            + str(len(content)).encode("ascii")
            + b" >>\nstream\n"
            + content
            + b"\nendstream"
        ),
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for object_number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{object_number} 0 obj\n".encode("ascii"))
        output.extend(body + b"\nendobj\n")

    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF"
        ).encode("ascii")
    )
    return bytes(output)


def test_extract_pages_reads_text_from_a_pdf():
    pages = extract_pages(make_text_pdf("Campus guide"), "guide.pdf")

    assert len(pages) == 1
    assert pages[0].source == "guide.pdf"
    assert pages[0].page == 1
    assert "Campus guide" in pages[0].text


def test_extract_pages_rejects_empty_or_textless_documents(monkeypatch):
    with pytest.raises(PDFProcessingError, match="empty"):
        extract_pages(b"", "empty.pdf")

    class TextlessReader:
        is_encrypted = False
        pages = [SimpleNamespace(extract_text=lambda: " \n")]

    monkeypatch.setattr(pdf_processor, "PdfReader", lambda _: TextlessReader())
    with pytest.raises(PDFProcessingError, match="No extractable text"):
        extract_pages(b"%PDF-test", "scan.pdf")


def test_extract_pages_preserves_source_and_original_page_numbers(monkeypatch):
    class FakeReader:
        is_encrypted = False
        pages = [
            SimpleNamespace(extract_text=lambda: "  "),
            SimpleNamespace(extract_text=lambda: "Course registration opens Monday."),
        ]

    monkeypatch.setattr(pdf_processor, "PdfReader", lambda _: FakeReader())

    pages = extract_pages(b"%PDF-test", "handbook.pdf")

    assert pages == [
        PageText(
            source="handbook.pdf",
            page=2,
            text="Course registration opens Monday.",
        )
    ]


def test_extract_pages_rejects_unreadable_pdf(monkeypatch):
    def unreadable_reader(_):
        raise PdfReadError("invalid input")

    monkeypatch.setattr(pdf_processor, "PdfReader", unreadable_reader)

    with pytest.raises(PDFProcessingError, match="not a readable PDF"):
        extract_pages(b"not a pdf", "notes.pdf")


def test_chunk_pages_overlaps_text_and_keeps_page_metadata():
    text = " ".join(f"term{index}" for index in range(80))
    chunks = chunk_pages(
        [PageText(source="guide.pdf", page=4, text=text)],
        chunk_size=100,
        overlap=20,
    )

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 100 for chunk in chunks)
    assert set(chunks[0].text.split()).intersection(chunks[1].text.split())
    assert chunks[1].text.startswith("term")
    assert all(chunk.source == "guide.pdf" and chunk.page == 4 for chunk in chunks)
    assert len({chunk.id for chunk in chunks}) == len(chunks)
