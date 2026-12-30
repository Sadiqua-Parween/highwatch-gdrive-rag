"""Sentence-aware chunking with overlap and rich document metadata."""

from __future__ import annotations

import hashlib
import re
from typing import Any

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
PAGE_MARKER = re.compile(r"^\[Page (\d+)\]$")


def _word_count(text: str) -> int:
    return len(text.split())


def classify_access(folder_path: str) -> str:
    parts = {p.lower() for p in folder_path.split("/") if p}
    return "restricted" if "restricted" in parts else "internal"


def is_archived_folder(folder_path: str) -> bool:
    parts = {p.lower() for p in folder_path.split("/") if p}
    return "archive" in parts or "archived" in parts


def chunk_document(
    *,
    doc_id: str,
    file_name: str,
    folder_path: str,
    text: str,
    modified_time: str,
    source: str = "gdrive",
    target_words: int = 140,
    overlap_words: int = 30,
) -> list[dict[str, Any]]:
    """Split cleaned text into overlapping chunks with full metadata."""
    access_level = classify_access(folder_path)
    is_archived = is_archived_folder(folder_path)
    doc_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    chunks: list[dict[str, Any]] = []
    buf: list[str] = []
    buf_pages: set[int] = set()
    current_page: int | None = None

    def flush() -> None:
        nonlocal buf, buf_pages
        if not buf:
            return
        chunk_text = " ".join(buf).strip()
        if not chunk_text:
            buf, buf_pages = [], set()
            return
        idx = len(chunks)
        chunks.append(
            {
                "chunk_id": f"{doc_id}::c{idx:03d}",
                "doc_id": doc_id,
                "file_name": file_name,
                "folder_path": folder_path,
                "source": source,
                "access_level": access_level,
                "is_archived": is_archived,
                "modified_time": modified_time,
                "content_hash": doc_hash,
                "pages": sorted(buf_pages) if buf_pages else [],
                "chunk_text": chunk_text,
            }
        )
        # Keep trailing sentences for overlap across chunk boundaries
        tail: list[str] = []
        n = 0
        for s in reversed(buf):
            n += _word_count(s)
            tail.insert(0, s)
            if n >= overlap_words:
                break
        # Prevent infinite carry if a single sentence already exceeds target_words
        if _word_count(" ".join(tail)) >= target_words:
            buf, buf_pages = [], set()
        else:
            buf, buf_pages = tail, set()

    # Preserve paragraph breaks while tracking [Page N] markers from PDFs
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    for para in paragraphs:
        lines = para.split("\n")
        non_marker_lines: list[str] = []
        for ln in lines:
            m = PAGE_MARKER.match(ln.strip())
            if m:
                current_page = int(m.group(1))
            else:
                non_marker_lines.append(ln)
        body = " ".join(non_marker_lines).strip()
        if not body:
            continue

        sentences = [s.strip() for s in SENT_SPLIT.split(body) if s.strip()]
        for s in sentences:
            if _word_count(s) > target_words:
                words = s.split()
                parts = [
                    " ".join(words[i : i + target_words])
                    for i in range(0, len(words), target_words)
                ]
            else:
                parts = [s]

            for part in parts:
                buf.append(part)
                if current_page is not None:
                    buf_pages.add(current_page)
                if _word_count(" ".join(buf)) >= target_words:
                    flush()

    flush()
    return chunks
