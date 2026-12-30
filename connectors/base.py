"""Shared connector interfaces and dataclasses."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class RemoteFileMeta:
    doc_id: str
    file_name: str
    mime_type: str
    modified_time: str
    folder_path: str = ""
    md5_checksum: str = ""
    source: str = "gdrive"
    size_bytes: int = 0


@dataclass(frozen=True)
class FetchedDocument:
    meta: RemoteFileMeta
    content: bytes
    exported_mime_type: str


class BaseConnector(ABC):
    """Contract implemented by Google Drive and Local Folder connectors."""

    @abstractmethod
    def list_files(self) -> list[RemoteFileMeta]:
        """List non-trashed files recursively with folder metadata."""

    @abstractmethod
    def fetch_file(self, meta: RemoteFileMeta) -> FetchedDocument:
        """Download binary bytes (or export Google Docs as text/plain)."""
