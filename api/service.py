"""Core orchestration for incremental sync and grounded RAG question answering."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import config as C
from connectors import BaseConnector, GoogleDriveConnector, LocalFolderConnector
from embedding import BaseEmbedder, build_embedder
from processing import SkipDocumentError, chunk_document, clean_text, extract_text
from search import BaseVectorStore, FaissVectorStore, OpenSearchVectorStore
from .cache import QueryCache
from .llm import SYSTEM_PROMPT, BaseLLM, build_llm, build_user_prompt

logger = logging.getLogger(__name__)
REFUSAL_TEXT = "I couldn't find that in the available documents."


class RAGService:
    def __init__(
        self,
        *,
        embedder: BaseEmbedder | None = None,
        store: BaseVectorStore | None = None,
        llm: BaseLLM | None = None,
        state_file: Path | None = None,
        raw_docs_dir: Path | None = None,
        cache: QueryCache | None = None,
        target_words: int = C.CHUNK_TARGET_WORDS,
        overlap_words: int = C.CHUNK_OVERLAP_WORDS,
        top_k: int = C.TOP_K,
        min_sim: float = C.MIN_SIM,
    ):
        self.embedder = embedder or build_embedder(
            provider=C.EMBED_PROVIDER,
            model=C.EMBED_MODEL,
            ollama_url=C.OLLAMA_URL,
            batch_size=C.EMBED_BATCH_SIZE,
        )
        if store is not None:
            self.store = store
        elif C.SEARCH_BACKEND == "opensearch":
            self.store = OpenSearchVectorStore(C.OPENSEARCH_URL, C.OPENSEARCH_INDEX)
        else:
            self.store = FaissVectorStore(C.FAISS_DIR)

        self.llm = llm or build_llm(
            provider=C.LLM_PROVIDER,
            model=C.LLM_MODEL,
            ollama_url=C.OLLAMA_URL,
            openai_api_key=C.OPENAI_API_KEY,
            openai_base_url=C.OPENAI_BASE_URL,
        )
        self.state_file = Path(state_file or C.STATE_FILE)
        self.raw_docs_dir = Path(raw_docs_dir or C.RAW_DOCS_DIR)
        self.cache = cache or QueryCache(ttl_seconds=C.CACHE_TTL_SECONDS, max_size=C.CACHE_MAX_SIZE)
        self.target_words = target_words
        self.overlap_words = overlap_words
        self.top_k = top_k
        self.min_sim = min_sim

        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.raw_docs_dir.mkdir(parents=True, exist_ok=True)
        self._state: dict[str, dict[str, Any]] = self._load_state()

    def _load_state(self) -> dict[str, dict[str, Any]]:
        if self.state_file.exists():
            with open(self.state_file) as f:
                return json.load(f)
        return {}

    def _save_state(self) -> None:
        with open(self.state_file, "w") as f:
            json.dump(self._state, f, indent=2)

    def _build_connector(self, source: str | None = None, folder_id: str | None = None) -> BaseConnector:
        src = (source or C.SYNC_SOURCE).lower()
        if src == "local":
            if not C.LOCAL_DATA_DIR:
                raise ValueError("LOCAL_DATA_DIR must be set when SYNC_SOURCE=local")
            return LocalFolderConnector(C.LOCAL_DATA_DIR)
        if src == "gdrive":
            return GoogleDriveConnector(
                folder_id=folder_id or C.GDRIVE_FOLDER_ID,
                service_account_file=C.GDRIVE_SERVICE_ACCOUNT_FILE or None,
                oauth_client_file=C.GDRIVE_OAUTH_CLIENT_FILE or None,
                token_file=C.GDRIVE_TOKEN_FILE or None,
            )
        raise ValueError(f"Unsupported sync source: {src}")

    def sync(
        self,
        *,
        connector: BaseConnector | None = None,
        source: str | None = None,
        folder_id: str | None = None,
        force_reindex: bool = False,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        src_name = (source or C.SYNC_SOURCE).lower()
        conn = connector or self._build_connector(source=src_name, folder_id=folder_id)

        remote_files = conn.list_files()
        seen_ids: set[str] = set()

        added: list[str] = []
        updated: list[str] = []
        renamed: list[str] = []
        deleted: list[str] = []
        skipped: list[dict[str, str]] = []
        unchanged = 0
        index_dirty = False

        for meta in remote_files:
            seen_ids.add(meta.doc_id)
            prev = None if force_reindex else self._state.get(meta.doc_id)

            # Fast path: file unchanged (same doc_id, modified_time, checksum, name, folder)
            if prev is not None:
                same_content = (
                    prev.get("modified_time") == meta.modified_time
                    and (not meta.md5_checksum or prev.get("md5_checksum") == meta.md5_checksum)
                )
                same_location = (
                    prev.get("file_name") == meta.file_name
                    and prev.get("folder_path") == meta.folder_path
                )
                if same_content and same_location:
                    unchanged += 1
                    continue

                # Rename/move only: update metadata without re-embedding!
                if same_content and not same_location:
                    access_level = "restricted" if "restricted" in {p.lower() for p in meta.folder_path.split("/") if p} else "internal"
                    is_archived = bool({"archive", "archived"} & {p.lower() for p in meta.folder_path.split("/") if p})
                    self.store.update_document_metadata(
                        meta.doc_id,
                        {
                            "file_name": meta.file_name,
                            "folder_path": meta.folder_path,
                            "access_level": access_level,
                            "is_archived": is_archived,
                        },
                    )
                    prev["file_name"] = meta.file_name
                    prev["folder_path"] = meta.folder_path
                    prev["access_level"] = access_level
                    prev["is_archived"] = is_archived
                    renamed.append(meta.file_name)
                    index_dirty = True
                    continue

            # Fetch and extract text
            try:
                fetched = conn.fetch_file(meta)
                raw_text = extract_text(fetched.content, fetched.exported_mime_type, meta.file_name)
            except SkipDocumentError as e:
                skipped.append(
                    {
                        "file_name": meta.file_name,
                        "folder_path": meta.folder_path,
                        "reason": e.reason,
                        "detail": e.message,
                    }
                )
                logger.warning("Skipped %s/%s: %s", meta.folder_path, meta.file_name, e)
                # If an existing file became empty/corrupt, remove stale chunks
                if meta.doc_id in self._state:
                    self.store.delete_document(meta.doc_id)
                    del self._state[meta.doc_id]
                    deleted.append(meta.file_name)
                    index_dirty = True
                continue

            cleaned = clean_text(raw_text)
            if not cleaned:
                skipped.append(
                    {
                        "file_name": meta.file_name,
                        "folder_path": meta.folder_path,
                        "reason": "empty_file",
                        "detail": "File was empty after text cleanup",
                    }
                )
                continue

            content_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]

            # Save cleaned text locally for auditability/debugging
            safe_path = self.raw_docs_dir / f"{meta.doc_id}.txt"
            safe_path.write_text(cleaned, encoding="utf-8")

            # If hash matches previous even though modified_time bumped, update metadata only
            if prev is not None and prev.get("content_hash") == content_hash:
                self.store.update_document_metadata(
                    meta.doc_id,
                    {
                        "file_name": meta.file_name,
                        "folder_path": meta.folder_path,
                        "modified_time": meta.modified_time,
                    },
                )
                prev["modified_time"] = meta.modified_time
                prev["md5_checksum"] = meta.md5_checksum
                if prev.get("file_name") != meta.file_name or prev.get("folder_path") != meta.folder_path:
                    prev["file_name"] = meta.file_name
                    prev["folder_path"] = meta.folder_path
                    renamed.append(meta.file_name)
                else:
                    unchanged += 1
                index_dirty = True
                continue

            chunks = chunk_document(
                doc_id=meta.doc_id,
                file_name=meta.file_name,
                folder_path=meta.folder_path,
                text=cleaned,
                modified_time=meta.modified_time,
                source=meta.source,
                target_words=self.target_words,
                overlap_words=self.overlap_words,
            )
            vectors = self.embedder.embed_documents([c["chunk_text"] for c in chunks])
            self.store.upsert_document(meta.doc_id, chunks, vectors)

            self._state[meta.doc_id] = {
                "doc_id": meta.doc_id,
                "file_name": meta.file_name,
                "folder_path": meta.folder_path,
                "source": meta.source,
                "access_level": chunks[0]["access_level"],
                "is_archived": chunks[0]["is_archived"],
                "modified_time": meta.modified_time,
                "md5_checksum": meta.md5_checksum,
                "content_hash": content_hash,
                "chunk_count": len(chunks),
            }
            if prev is not None:
                updated.append(meta.file_name)
            else:
                added.append(meta.file_name)
            index_dirty = True

        # Handle deleted / trashed files
        removed_ids = [doc_id for doc_id in list(self._state.keys()) if doc_id not in seen_ids]
        for doc_id in removed_ids:
            removed_meta = self._state.pop(doc_id)
            self.store.delete_document(doc_id)
            raw_copy = self.raw_docs_dir / f"{doc_id}.txt"
            if raw_copy.exists():
                raw_copy.unlink()
            deleted.append(removed_meta["file_name"])
            index_dirty = True

        if index_dirty or force_reindex:
            self.store.save()
            self._save_state()
            self.cache.clear()

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return {
            "source": src_name,
            "added": added,
            "updated": updated,
            "renamed": renamed,
            "deleted": deleted,
            "unchanged": unchanged,
            "skipped": skipped,
            "total_documents": len(self._state),
            "total_chunks": self.store.count_chunks(),
            "duration_ms": elapsed_ms,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        return sorted(self._state.values(), key=lambda d: (d.get("folder_path", ""), d.get("file_name", "")))

    def ask(
        self,
        *,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        include_archived: bool = False,
        include_restricted: bool = False,
    ) -> dict[str, Any]:
        clean_q = query.strip()
        k = top_k or self.top_k
        clean_filters = {key: val for key, val in (filters or {}).items() if val is not None and val != ""}

        cache_key = QueryCache.make_key(clean_q, k, clean_filters, include_archived, include_restricted)
        cached_val = self.cache.get(cache_key)
        if cached_val is not None:
            cached_val["cached"] = True
            return cached_val

        q_vec = self.embedder.embed_query(clean_q)
        hits = self.store.search(
            q_vec,
            top_k=k,
            filters=clean_filters,
            include_archived=include_archived,
            include_restricted=include_restricted,
        )
        if not hits or hits[0].score < self.min_sim:
            top_score = round(hits[0].score, 3) if hits else 0.0
            result = {
                "answer": REFUSAL_TEXT,
                "sources": [],
                "source_details": [],
                "grounded": False,
                "cached": False,
                "top_score": top_score,
            }
            self.cache.set(cache_key, result)
            return result

        # Keep chunks that pass a secondary floor relative to min_sim
        selected_hits = [h for h in hits if h.score >= self.min_sim * 0.8]
        context_blocks = []
        source_details = []
        unique_sources: list[str] = []

        for h in selected_hits:
            c = h.chunk
            page_str = f"p.{'-'.join(map(str, c['pages']))}" if c.get("pages") else "doc"
            label = f"[file: {c['file_name']} | folder: {c.get('folder_path') or '/'} | {page_str}]"
            context_blocks.append(f"{label}\n{c['chunk_text']}")
            source_details.append(
                {
                    "doc_id": c["doc_id"],
                    "file_name": c["file_name"],
                    "folder_path": c.get("folder_path", ""),
                    "chunk_id": c["chunk_id"],
                    "pages": c.get("pages", []),
                    "score": round(h.score, 3),
                    "is_archived": bool(c.get("is_archived", False)),
                    "access_level": c.get("access_level", "internal"),
                }
            )
            if c["file_name"] not in unique_sources:
                unique_sources.append(c["file_name"])

        user_prompt = build_user_prompt(clean_q, context_blocks)
        answer_text = self.llm.generate(SYSTEM_PROMPT, user_prompt)

        # If LLM itself refused, don't advertise irrelevant sources
        is_refusal = REFUSAL_TEXT.lower() in answer_text.lower() or "couldn't find that" in answer_text.lower()
        result = {
            "answer": answer_text,
            "sources": [] if is_refusal else unique_sources,
            "source_details": source_details,
            "grounded": not is_refusal,
            "cached": False,
            "top_score": round(hits[0].score, 3),
        }
        self.cache.set(cache_key, result)
        return result
