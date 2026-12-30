"""Optional OpenSearch KNN vector store backend (selected via SEARCH_BACKEND=opensearch)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BaseVectorStore, SearchHit


class OpenSearchVectorStore(BaseVectorStore):
    def __init__(self, url: str, index_name: str = "gdrive_rag_chunks"):
        from opensearchpy import OpenSearch

        self.index_name = index_name
        self.client = OpenSearch(hosts=[url], use_ssl=url.startswith("https"), verify_certs=False)

    def _ensure_index(self, dim: int) -> None:
        if self.client.indices.exists(index=self.index_name):
            return
        body = {
            "settings": {"index": {"knn": True}},
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "file_name": {"type": "keyword"},
                    "folder_path": {"type": "keyword"},
                    "source": {"type": "keyword"},
                    "access_level": {"type": "keyword"},
                    "is_archived": {"type": "boolean"},
                    "modified_time": {"type": "keyword"},
                    "content_hash": {"type": "keyword"},
                    "pages": {"type": "integer"},
                    "chunk_text": {"type": "text"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": dim,
                        "method": {"name": "hnsw", "space_type": "cosinesimil", "engine": "nmslib"},
                    },
                }
            },
        }
        self.client.indices.create(index=self.index_name, body=body)

    def upsert_document(self, doc_id: str, chunks: list[dict[str, Any]], vectors: np.ndarray) -> None:
        self.delete_document(doc_id)
        if not chunks:
            return
        vecs = np.asarray(vectors, dtype="float32")
        self._ensure_index(vecs.shape[1])
        for chunk, vec in zip(chunks, vecs):
            doc = {**chunk, "embedding": vec.tolist()}
            self.client.index(index=self.index_name, id=chunk["chunk_id"], body=doc)
        self.client.indices.refresh(index=self.index_name)

    def delete_document(self, doc_id: str) -> int:
        if not self.client.indices.exists(index=self.index_name):
            return 0
        resp = self.client.delete_by_query(
            index=self.index_name,
            body={"query": {"term": {"doc_id": doc_id}}},
            refresh=True,
        )
        return int(resp.get("deleted", 0))

    def update_document_metadata(self, doc_id: str, updates: dict[str, Any]) -> int:
        if not self.client.indices.exists(index=self.index_name):
            return 0
        script_lines = [f"ctx._source.{k} = params.{k}" for k in updates]
        resp = self.client.update_by_query(
            index=self.index_name,
            body={
                "query": {"term": {"doc_id": doc_id}},
                "script": {"source": "; ".join(script_lines), "params": updates},
            },
            refresh=True,
        )
        return int(resp.get("updated", 0))

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        include_archived: bool = False,
        include_restricted: bool = False,
    ) -> list[SearchHit]:
        if not self.client.indices.exists(index=self.index_name):
            return []
        must_not = []
        must = []
        if not include_archived:
            must_not.append({"term": {"is_archived": True}})
        if not include_restricted:
            must_not.append({"term": {"access_level": "restricted"}})
        for k, v in (filters or {}).items():
            if v is not None and v != "":
                must.append({"term": {k: v}})

        query: dict[str, Any] = {
            "knn": {
                "embedding": {
                    "vector": np.asarray(query_vector, dtype="float32").tolist(),
                    "k": top_k,
                }
            }
        }
        if must or must_not:
            query = {"bool": {"must": [query, *must], "must_not": must_not}}

        resp = self.client.search(
            index=self.index_name,
            body={"size": top_k, "query": query, "_source": {"excludes": ["embedding"]}},
        )
        hits: list[SearchHit] = []
        for h in resp.get("hits", {}).get("hits", []):
            hits.append(SearchHit(chunk=h["_source"], score=float(h["_score"])))
        return hits

    def count_chunks(self) -> int:
        if not self.client.indices.exists(index=self.index_name):
            return 0
        return int(self.client.count(index=self.index_name)["count"])

    def save(self) -> None:
        if self.client.indices.exists(index=self.index_name):
            self.client.indices.refresh(index=self.index_name)
