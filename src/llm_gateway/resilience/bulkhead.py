"""Per-Provider Semaphore Bulkheads (Day 30)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager


class BulkheadFullError(Exception):
    def __init__(self, provider: str) -> None:
        super().__init__(f"Bulkhead concurrency cap reached for provider '{provider}'")
        self.provider = provider


class BulkheadPool:
    """Watertight concurrency compartments isolating each LLM provider."""

    def __init__(self, default_limit: int = 100) -> None:
        self._default_limit = default_limit
        self._semaphores: dict[str, asyncio.Semaphore] = {}

    def configure(self, provider: str, limit: int) -> None:
        self._semaphores[provider] = asyncio.Semaphore(limit)

    def _get_sem(self, provider: str) -> asyncio.Semaphore:
        if provider not in self._semaphores:
            self._semaphores[provider] = asyncio.Semaphore(self._default_limit)
        return self._semaphores[provider]

    @asynccontextmanager
    async def acquire(self, provider: str, acquire_timeout_sec: float = 0.05) -> AsyncIterator[None]:
        sem = self._get_sem(provider)
        try:
            await asyncio.wait_for(sem.acquire(), timeout=acquire_timeout_sec)
        except asyncio.TimeoutError as exc:
            raise BulkheadFullError(provider) from exc
        try:
            yield
        finally:
            sem.release()
