from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass
class CacheEntry(Generic[T]):
    value: T
    expires_at: float


class TTLCache(Generic[T]):
    def __init__(self, max_items: int, ttl_seconds: int) -> None:
        self.max_items = max_items
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, CacheEntry[T]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> T | None:
        entry = self._store.get(key)
        now = time.monotonic()
        if entry is None:
            self.misses += 1
            return None
        if entry.expires_at <= now:
            self._store.pop(key, None)
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return entry.value

    def set(self, key: str, value: T) -> None:
        now = time.monotonic()
        self._store[key] = CacheEntry(value=value, expires_at=now + self.ttl_seconds)
        self._store.move_to_end(key)
        self._evict_expired(now)
        while len(self._store) > self.max_items:
            self._store.popitem(last=False)

    def _evict_expired(self, now: float | None = None) -> None:
        current = time.monotonic() if now is None else now
        expired = [key for key, entry in self._store.items() if entry.expires_at <= current]
        for key in expired:
            self._store.pop(key, None)

    def __len__(self) -> int:
        self._evict_expired()
        return len(self._store)
