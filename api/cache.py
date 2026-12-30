"""Simple thread-safe TTL + LRU query cache, automatically invalidated on sync."""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from typing import Any


class QueryCache:
    def __init__(self, ttl_seconds: int = 300, max_size: int = 128):
        self.ttl_seconds = ttl_seconds
        self.max_size = max_size
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    @staticmethod
    def make_key(
        query: str,
        top_k: int,
        filters: dict[str, Any] | None,
        include_archived: bool,
        include_restricted: bool,
    ) -> str:
        payload = {
            "q": " ".join(query.lower().split()),
            "k": top_k,
            "f": filters or {},
            "arch": include_archived,
            "rest": include_restricted,
        }
        return json.dumps(payload, sort_keys=True)

    def get(self, key: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return dict(value)

    def set(self, key: str, value: dict[str, Any]) -> None:
        if self.max_size <= 0 or self.ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._store[key] = (expires_at, dict(value))
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._store)
