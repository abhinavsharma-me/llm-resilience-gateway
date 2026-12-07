"""Singleflight Request Coalescing keyed strictly by (tenant_id, acl_group_hash, prompt_hash) (Day 33)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from llm_gateway.ports.store import StateStorePort
from llm_gateway.store.redis_keys import RedisKeys, RedisTTLs

T = TypeVar("T")


class SingleflightCoalescer:
    """Merges identical concurrent in-flight LLM requests into a single upstream call."""

    def __init__(self, store: StateStorePort) -> None:
        self._store = store
        self._inflight: dict[str, asyncio.Future[Any]] = {}

    async def execute(
        self,
        *,
        tenant_id: str,
        acl_group_hash: str,
        prompt_hash: str,
        fn: Callable[[], Awaitable[T]],
    ) -> tuple[T, bool]:
        """Returns (result, was_coalesced)."""
        lock_key = RedisKeys.singleflight_lock(tenant_id, acl_group_hash, prompt_hash)
        existing = self._inflight.get(lock_key)
        if existing is not None:
            result = await asyncio.shield(existing)
            return result, True

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[T] = loop.create_future()
        # Prevent 'Future exception was never retrieved' when there are no waiters
        fut.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
        self._inflight[lock_key] = fut
        owner_id = uuid.uuid4().hex
        await self._store.set_nx(lock_key, owner_id, ttl_sec=RedisTTLs.SINGLEFLIGHT_LOCK)

        try:
            result = await fn()
            if not fut.done():
                fut.set_result(result)
            return result, False
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            self._inflight.pop(lock_key, None)
            await self._store.delete(lock_key)
