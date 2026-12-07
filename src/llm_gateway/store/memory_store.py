"""Zero-dependency In-Memory StateStorePort (for local dev, tests, and Redis fail-open fallback)."""
from __future__ import annotations

import math
import time


class InMemoryStateStore:
    def __init__(self) -> None:
        self._kv: dict[str, tuple[str, float]] = {}
        self._zsets: dict[str, list[tuple[float, str]]] = {}
        self._buckets: dict[str, tuple[float, float, float]] = {}  # key -> (tokens, last_ms, expires_at)

    def _now(self) -> float:
        return time.monotonic()

    async def get(self, key: str) -> str | None:
        item = self._kv.get(key)
        if not item:
            return None
        val, exp = item
        if self._now() >= exp:
            self._kv.pop(key, None)
            return None
        return val

    async def set(self, key: str, value: str, ttl_sec: int) -> None:
        self._kv[key] = (value, self._now() + ttl_sec)

    async def set_nx(self, key: str, value: str, ttl_sec: int) -> bool:
        existing = await self.get(key)
        if existing is not None:
            return False
        await self.set(key, value, ttl_sec)
        return True

    async def delete(self, key: str) -> None:
        self._kv.pop(key, None)

    async def zadd_and_count(
        self, key: str, member: str, score: float, window_sec: float, ttl_sec: int
    ) -> list[str]:
        cutoff = score - window_sec
        entries = self._zsets.get(key, [])
        entries = [(s, m) for s, m in entries if s >= cutoff]
        entries.append((score, member))
        self._zsets[key] = entries
        return [m for _, m in entries]

    async def token_bucket_consume(
        self, key: str, capacity: float, refill_per_sec: float, cost: float, ttl_sec: int
    ) -> tuple[bool, float, int]:
        now_ms = time.time() * 1000.0
        now_mono = self._now()
        entry = self._buckets.get(key)
        if entry is None or now_mono >= entry[2]:
            tokens, last_ms = capacity, now_ms
        else:
            tokens, last_ms, _ = entry

        elapsed_sec = max(0.0, (now_ms - last_ms) / 1000.0)
        tokens = min(capacity, tokens + elapsed_sec * refill_per_sec)
        if tokens >= cost:
            tokens -= cost
            self._buckets[key] = (tokens, now_ms, now_mono + ttl_sec)
            return True, math.floor(tokens), 0

        deficit = cost - tokens
        retry_ms = math.ceil((deficit / max(refill_per_sec, 1e-6)) * 1000.0)
        self._buckets[key] = (tokens, now_ms, now_mono + ttl_sec)
        return False, math.floor(tokens), retry_ms

    async def token_bucket_refund(
        self, key: str, capacity: float, refund: float, ttl_sec: int
    ) -> None:
        if refund <= 0:
            return
        now_mono = self._now()
        entry = self._buckets.get(key)
        if entry is None or now_mono >= entry[2]:
            return
        tokens, last_ms, _ = entry
        tokens = min(capacity, tokens + refund)
        self._buckets[key] = (tokens, last_ms, now_mono + ttl_sec)
