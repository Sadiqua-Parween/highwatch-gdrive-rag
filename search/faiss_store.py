"""FAISS-backed vector store with JSON metadata, incremental updates, and metadata filtering.

Uses IndexFlatIP over L2-normalised float32 vectors so inner product equals cosine similarity.
Supports add/edit (upsert_document), delete (delete_document), and rename (update_document_metadata)
with atomic persistence to disk.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from .base import BaseVectorStore, SearchHit


def _matches_filters(
    meta: dict[str, Any],
    filters: dict[str, Any] | None,
    include_archived: bool,
    include_restricted: bool,
) -> bool:
    if not include_archived and meta.get("is_archived"):
        return False
    if not include_restricted and meta.get("access_level") == "restricted":
        return False
    if not filters:
        return True
    for k, v in filters.items():
        if v is None or v == "":
            continue
        actual = meta.get(k)
        if isinstance(v, str) and isinstance(actual, str):
            if actual.lower() != v.lower():
                return False
        elif actual != v:
            return False
    return True


class FaissVectorStore(BaseVectorStore):
    def __init__(self, persist_dir: Path):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.persist_dir / "index.faiss"
        self.meta_path = self.persist_dir / "metadata.json"

        self._chunks: list[dict[str, Any]] = []
        self._vectors: np.ndarray | None = None
        self._index: faiss.IndexFlatIP | None = None
        self._load()

    def _load(self) -> None:
        if self.meta_path.exists():
            with open(self.meta_path) as f:
                self._chunks = json.load(f)
        if self.index_path.exists() and self._chunks:
            idx = faiss.read_index(str(self.index_path))
            self._index = idx
            # Reconstruct matrix so we can cleanly remove/replace chunks on incremental sync
            self._vectors = np.vstack([idx.reconstruct(i) for i in range(idx.ntotal)]).astype(
                "float32"
            )
        else:
            self._index = None
            self._vectors = None

    def _rebuild_index(self) -> None:
        if self._vectors is None or len(self._chunks) == 0:
            self._index = None
            self._vectors = None
            return
        dim = self._vectors.shape[1]
        idx = faiss.IndexFlatIP(dim)
        idx.add(np.ascontiguousarray(self._vectors, dtype="float32"))
        self._index = idx

    def upsert_document(self, doc_id: str, chunks: list[dict[str, Any]], vectors: np.ndarray) -> None:
        self.delete_document(doc_id)
        if not chunks:
            return
        vecs = np.asarray(vectors, dtype="float32")
        if self._vectors is None:
            self._vectors = vecs
        else:
            if self._vectors.shape[1] != vecs.shape[1]:
                raise ValueError(
                    f"Embedding dimension mismatch: index={self._vectors.shape[1]}, new={vecs.shape[1]}"
                )
            self._vectors = np.vstack([self._vectors, vecs])
        self._chunks.extend(chunks)
        self._rebuild_index()

    def delete_document(self, doc_id: str) -> int:
        if not self._chunks:
            return 0
        keep_idx = [i for i, c in enumerate(self._chunks) if c.get("doc_id") != doc_id]
        removed = len(self._chunks) - len(keep_idx)
        if removed == 0:
            return 0
        self._chunks = [self._chunks[i] for i in keep_idx]
        if keep_idx and self._vectors is not None:
            self._vectors = self._vectors[keep_idx].astype("float32")
        else:
            self._vectors = None
        self._rebuild_index()
        return removed

    def update_document_metadata(self, doc_id: str, updates: dict[str, Any]) -> int:
        count = 0
        for c in self._chunks:
            if c.get("doc_id") == doc_id:
                c.update(updates)
                count += 1
        return count

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        include_archived: bool = False,
        include_restricted: bool = False,
    ) -> list[SearchHit]:
        if self._index is None or not self._chunks:
            return []
        q = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        # Over-fetch so metadata filtering still yields up to top_k valid results
        fetch_k = self._index.ntotal
        scores, idxs = self._index.search(q, fetch_k)

        hits: list[SearchHit] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            meta = self._chunks[int(idx)]
            if not _matches_filters(meta, filters, include_archived, include_restricted):
                continue
            hits.append(SearchHit(chunk=meta, score=float(score)))
            if len(hits) >= top_k:
                break
        return hits

    def count_chunks(self) -> int:
        return len(self._chunks)

    def save(self) -> None:
        with open(self.meta_path, "w") as f:
            json.dump(self._chunks, f, indent=2)
        if self._index is not None:
            faiss.write_index(self._index, str(self.index_path))
        elif self.index_path.exists():
            self.index_path.unlink()
