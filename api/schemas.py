"""Pydantic schemas for API requests and responses."""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


class SyncRequest(BaseModel):
    source: Optional[str] = Field(
        default=None,
        description="Optional override: 'gdrive' or 'local'. Defaults to SYNC_SOURCE env var.",
    )
    folder_id: Optional[str] = Field(
        default=None,
        description="Optional Google Drive folder ID override.",
    )
    force_reindex: bool = Field(
        default=False,
        description="If true, re-processes all files ignoring incremental sync state.",
    )


class SkippedFile(BaseModel):
    file_name: str
    folder_path: str
    reason: str
    detail: str


class SyncResponse(BaseModel):
    source: str
    added: list[str]
    updated: list[str]
    renamed: list[str]
    deleted: list[str]
    unchanged: int
    skipped: list[SkippedFile]
    total_documents: int
    total_chunks: int
    duration_ms: int


class AskFilters(BaseModel):
    file_name: Optional[str] = None
    folder_path: Optional[str] = None
    doc_id: Optional[str] = None
    source: Optional[str] = None


class AskRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    filters: Optional[AskFilters] = None
    include_archived: bool = Field(
        default=False,
        description="Set true to search outdated files under Archive/.",
    )
    include_restricted: bool = Field(
        default=False,
        description="Set true only for authorized callers searching Restricted/.",
    )


class SourceDetail(BaseModel):
    doc_id: str
    file_name: str
    folder_path: str
    chunk_id: str
    pages: list[int]
    score: float
    is_archived: bool
    access_level: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    source_details: list[SourceDetail]
    grounded: bool
    cached: bool
    top_score: float


class DocumentSummary(BaseModel):
    doc_id: str
    file_name: str
    folder_path: str
    source: str
    access_level: str
    is_archived: bool
    modified_time: str
    content_hash: str
    chunk_count: int
