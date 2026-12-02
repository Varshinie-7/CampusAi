"""Persistent ChromaDB storage and semantic search."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings

from modules.pdf_processor import DocumentChunk

COLLECTION_NAME = "campus_documents"


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str
    page: int
    distance: float


class ChromaVectorStore:
    def __init__(self, persist_directory: str | Path = "data/chroma") -> None:
        path = Path(persist_directory)
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def replace_document(
        self,
        source: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Store a document's chunks and remove obsolete chunks for that source."""
        if not chunks:
            raise ValueError("A document must contain at least one text chunk.")
        if len(chunks) != len(embeddings):
            raise ValueError("Each document chunk must have one embedding.")
        if any(chunk.source != source for chunk in chunks):
            raise ValueError("All chunks must belong to the document being stored.")

        existing = self._collection.get(
            where={"source": source},
            include=["metadatas"],
        )
        previous_ids = set(existing["ids"])
        current_ids = [chunk.id for chunk in chunks]

        self._collection.upsert(
            ids=current_ids,
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {"source": chunk.source, "page": chunk.page} for chunk in chunks
            ],
            embeddings=embeddings,
        )

        obsolete_ids = previous_ids.difference(current_ids)
        if obsolete_ids:
            self._collection.delete(ids=list(obsolete_ids))

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if not query_embedding:
            raise ValueError("The query embedding cannot be empty.")

        count = self._collection.count()
        if count == 0:
            return []

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]
        return [
            RetrievedChunk(
                text=text,
                source=metadata["source"],
                page=int(metadata["page"]),
                distance=float(distance),
            )
            for text, metadata, distance in zip(documents, metadatas, distances)
        ]

    def list_sources(self) -> list[str]:
        records = self._collection.get(include=["metadatas"])
        return sorted(
            {
                metadata["source"]
                for metadata in records["metadatas"]
                if metadata and "source" in metadata
            }
        )

    def remove_document(self, source: str) -> None:
        self._collection.delete(where={"source": source})

    def clear(self) -> None:
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
