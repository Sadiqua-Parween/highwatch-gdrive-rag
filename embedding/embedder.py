"""Pluggable batch embedding layer.

Supports:
- "ollama" (default): local nomic-embed-text (768-dim, asymmetric prefixes)
- "sentence_transformers": local SentenceTransformer model (e.g. all-MiniLM-L6-v2)
- "fake": deterministic hash embedder for fast offline unit tests
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import httpx
import numpy as np


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype="float32")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class BaseEmbedder(ABC):
    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised float32 matrix of shape (n, dim)."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Return L2-normalised float32 vector of shape (dim,)."""


class OllamaEmbedder(BaseEmbedder):
    def __init__(self, base_url: str, model: str, batch_size: int = 16, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.batch_size = max(1, batch_size)
        self.timeout = timeout

    def _post_batch(self, inputs: list[str]) -> np.ndarray:
        r = httpx.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": inputs},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return _l2_normalize(np.array(r.json()["embeddings"], dtype="float32"))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype="float32")
        batches = []
        prefix = "search_document: " if "nomic" in self.model.lower() else ""
        for i in range(0, len(texts), self.batch_size):
            batch = [prefix + t for t in texts[i : i + self.batch_size]]
            batches.append(self._post_batch(batch))
        return np.vstack(batches)

    def embed_query(self, query: str) -> np.ndarray:
        prefix = "search_query: " if "nomic" in self.model.lower() else ""
        return self._post_batch([prefix + query])[0]


class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype="float32")
        vecs = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True)
        return np.asarray(vecs, dtype="float32")

    def embed_query(self, query: str) -> np.ndarray:
        vec = self.model.encode([query], normalize_embeddings=True)[0]
        return np.asarray(vec, dtype="float32")


class FakeEmbedder(BaseEmbedder):
    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            if len(w) < 2:
                continue
            idx = int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim
            v[idx] += 1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return _l2_normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_documents([query])[0]


def build_embedder(provider: str, model: str, ollama_url: str, batch_size: int = 16) -> BaseEmbedder:
    p = provider.lower()
    if p == "ollama":
        return OllamaEmbedder(base_url=ollama_url, model=model, batch_size=batch_size)
    if p == "sentence_transformers":
        return SentenceTransformerEmbedder(model_name=model, batch_size=batch_size)
    if p == "fake":
        return FakeEmbedder()
    raise ValueError(f"Unsupported EMBED_PROVIDER: {provider}")
