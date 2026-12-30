"""FastAPI application for Highwatch AI RAG + Google Drive service."""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException

import config as C
from .schemas import AskRequest, AskResponse, DocumentSummary, SyncRequest, SyncResponse
from .service import RAGService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(
    title="Highwatch AI — RAG over Google Drive",
    description="Sync PDFs, Google Docs, DOCX, and TXT files from Google Drive and ask grounded questions.",
    version="1.0.0",
)

_service: Optional[RAGService] = None
_sync_lock = asyncio.Lock()


def get_service() -> RAGService:
    global _service
    if _service is None:
        _service = RAGService()
    return _service


@app.get("/health")
def health():
    svc = get_service()
    return {
        "status": "ok",
        "search_backend": C.SEARCH_BACKEND,
        "embed_provider": C.EMBED_PROVIDER,
        "embed_model": C.EMBED_MODEL,
        "llm_provider": C.LLM_PROVIDER,
        "llm_model": C.LLM_MODEL,
        "documents": len(svc.list_documents()),
        "chunks": svc.store.count_chunks(),
        "cache_entries": svc.cache.size(),
    }


@app.get("/documents", response_model=list[DocumentSummary])
def list_documents():
    return get_service().list_documents()


@app.post("/sync-drive", response_model=SyncResponse)
async def sync_drive(body: SyncRequest = SyncRequest()):
    """Synchronize Google Drive (or local test folder) incrementally."""
    svc = get_service()
    async with _sync_lock:
        try:
            result = await asyncio.to_thread(
                svc.sync,
                source=body.source,
                folder_id=body.folder_id,
                force_reindex=body.force_reindex,
            )
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        except httpx.HTTPError:
            raise HTTPException(503, "Embedding backend unavailable or timed out.")
    return result


@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest):
    """Answer a question strictly from synced documents with source attribution."""
    q = body.query.strip()
    if not q:
        raise HTTPException(422, "Query cannot be empty")
    svc = get_service()
    if svc.store.count_chunks() == 0:
        raise HTTPException(400, "No documents indexed yet. Call POST /sync-drive first.")
    try:
        result = await asyncio.to_thread(
            svc.ask,
            query=q,
            top_k=body.top_k,
            filters=body.filters.model_dump() if body.filters else None,
            include_archived=body.include_archived,
            include_restricted=body.include_restricted,
        )
    except httpx.HTTPError:
        raise HTTPException(503, "Embedding or LLM backend unavailable or timed out.")
    return result
