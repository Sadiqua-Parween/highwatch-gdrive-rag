"""Vector store interface and result dataclass."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SearchHit:
    chunk: dict[str, Any]
    score: float


class BaseVectorStore(ABC):
    @abstractmethod
    def upsert_document(self, doc_id: str, chunks: list[dict[str, Any]], vectors) -> None:
        """Replace all chunks for doc_id with new chunks and embeddings."""

    @abstractmethod
    def delete_document(self, doc_id: str) -> int:
        """Delete all chunks for doc_id. Returns number of chunks removed."""

    @abstractmethod
    def update_document_metadata(self, doc_id: str, updates: dict[str, Any]) -> int:
        """Update metadata fields (e.g. file_name on rename) without re-embedding."""

    @abstractmethod
    def search(
        self,
        query_vector,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        include_archived: bool = False,
        include_restricted: bool = False,
    ) -> list[SearchHit]:
        """Return top_k matching chunks with metadata filtering applied."""

    @abstractmethod
    def count_chunks(self) -> int:
        """Return total indexed chunks."""

    @abstractmethod
    def save(self) -> None:
        """Persist index and metadata to durable storage."""
