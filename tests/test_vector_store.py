from modules.pdf_processor import DocumentChunk
from modules.vector_store import ChromaVectorStore


def test_search_returns_closest_chunk_and_source_page(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    chunks = [
        DocumentChunk("chunk-a", "Enrollment opens in March.", "calendar.pdf", 2),
        DocumentChunk("chunk-b", "The library closes at six.", "guide.pdf", 8),
    ]
    store.replace_document(
        "calendar.pdf",
        [chunks[0]],
        [[1.0, 0.0]],
    )
    store.replace_document(
        "guide.pdf",
        [chunks[1]],
        [[0.0, 1.0]],
    )

    results = store.search([1.0, 0.0], top_k=2)

    assert results[0].text == "Enrollment opens in March."
    assert results[0].source == "calendar.pdf"
    assert results[0].page == 2
    assert results[0].distance == 0.0


def test_replacing_document_removes_stale_chunks(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    original = DocumentChunk("old", "Old course schedule.", "schedule.pdf", 1)
    updated = DocumentChunk("new", "Updated course schedule.", "schedule.pdf", 3)

    store.replace_document("schedule.pdf", [original], [[1.0, 0.0]])
    store.replace_document("schedule.pdf", [updated], [[1.0, 0.0]])

    assert store.list_sources() == ["schedule.pdf"]
    results = store.search([1.0, 0.0])
    assert [result.text for result in results] == ["Updated course schedule."]
