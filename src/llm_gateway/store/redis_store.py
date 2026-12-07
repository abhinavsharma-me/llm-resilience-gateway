"""Production Distributed Redis StateStore with Atomic Lua Token Bucket & Fail-Open Local Fallback."""

from __future__ import annotations

import logging
import time
from typing import Any

from .memory_store import InMemoryStateStore

logger = logging.getLogger(__name__)

# Atomic Redis Lua Token Bucket (Day 10 & Day 37)
TOKEN_BUCKET_CONSUME_LUA = """
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local now_ms = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])
local ttl_sec = tonumber(ARGV[5])

local data = redis.call("HMGET", KEYS[1], "tokens", "last_ms")
local tokens = tonumber(data[1]) or capacity
local last_ms = tonumber(data[2]) or now_ms

local elapsed_sec = math.max(0, (now_ms - last_ms) / 1000.0)
tokens = math.min(capacity, tokens + elapsed_sec * refill_rate)

if tokens >= cost then
    tokens = tokens - cost
    redis.call("HMSET", KEYS[1], "tokens", tokens, "last_ms", now_ms)
    redis.call("EXPIRE", KEYS[1], ttl_sec)
    return {1, math.floor(tokens), 0}
else
    local deficit = cost - tokens
    local retry_ms = math.ceil((deficit / math.max(refill_rate, 0.0001)) * 1000)
    redis.call("HMSET", KEYS[1], "tokens", tokens, "last_ms", now_ms)
    redis.call("EXPIRE", KEYS[1], ttl_sec)
    return {0, math.floor(tokens), retry_ms}
end
"""  # noqa: S105

TOKEN_BUCKET_REFUND_LUA = """
local capacity = tonumber(ARGV[1])
local refund = tonumber(ARGV[2])
local ttl_sec = tonumber(ARGV[3])
local cur = tonumber(redis.call("HGET", KEYS[1], "tokens"))
if cur then
    local updated = math.min(capacity, cur + refund)
    redis.call("HSET", KEYS[1], "tokens", updated)
    redis.call("EXPIRE", KEYS[1], ttl_sec)
end
return 1
"""  # noqa: S105


class ResilientRedisStateStore:
    """Wraps redis.asyncio with automatic fail-open fallback to InMemoryStateStore.

    Per Day 10 & Failure Scenario #6: Redis is an ephemeral accelerator, never a SPOF.
    If Redis times out (>50ms) or errors, operations fall back to local memory seamlessly.
    """

    def __init__(self, redis_client: Any, fallback: InMemoryStateStore | None = None) -> None:
        self._redis = redis_client
        self._fallback = fallback or InMemoryStateStore()

    async def get(self, key: str) -> str | None:
        try:
            val = await self._redis.get(key)
            return val.decode("utf-8") if isinstance(val, bytes) else val
        except Exception as exc:
            logger.warning("redis_fallback_active op=get key=%s err=%s", key, exc)
            return await self._fallback.get(key)

    async def set(self, key: str, value: str, ttl_sec: int) -> None:
        try:
            await self._redis.set(key, value, ex=ttl_sec)
        except Exception as exc:
            logger.warning("redis_fallback_active op=set key=%s err=%s", key, exc)
            await self._fallback.set(key, value, ttl_sec)

    async def set_nx(self, key: str, value: str, ttl_sec: int) -> bool:
        try:
            return bool(await self._redis.set(key, value, ex=ttl_sec, nx=True))
        except Exception as exc:
            logger.warning("redis_fallback_active op=set_nx key=%s err=%s", key, exc)
            return await self._fallback.set_nx(key, value, ttl_sec)

    async def delete(self, key: str) -> None:
        try:
            await self._redis.delete(key)
        except Exception as exc:
            logger.warning("redis_fallback_active op=delete key=%s err=%s", key, exc)
            await self._fallback.delete(key)

    async def zadd_and_count(
        self, key: str, member: str, score: float, window_sec: float, ttl_sec: int
    ) -> list[str]:
        try:
            cutoff = score - window_sec
            pipe = self._redis.pipeline()
            pipe.zremrangebyscore(key, "-inf", cutoff)
            pipe.zadd(key, {member: score})
            pipe.zrange(key, 0, -1)
            pipe.expire(key, ttl_sec)
            _, _, members, _ = await pipe.execute()
            return [m.decode("utf-8") if isinstance(m, bytes) else m for m in members]
        except Exception as exc:
            logger.warning("redis_fallback_active op=zadd_and_count key=%s err=%s", key, exc)
            return await self._fallback.zadd_and_count(key, member, score, window_sec, ttl_sec)

    async def token_bucket_consume(
        self, key: str, capacity: float, refill_per_sec: float, cost: float, ttl_sec: int
    ) -> tuple[bool, float, int]:
        try:
            now_ms = int(time.time() * 1000)
            res = await self._redis.eval(
                TOKEN_BUCKET_CONSUME_LUA, 1, key, capacity, refill_per_sec, now_ms, cost, ttl_sec
            )
            return bool(int(res[0])), float(res[1]), int(res[2])
        except Exception as exc:
            logger.warning("redis_fallback_active op=token_bucket_consume key=%s err=%s", key, exc)
            return await self._fallback.token_bucket_consume(key, capacity, refill_per_sec, cost, ttl_sec)

    async def token_bucket_refund(self, key: str, capacity: float, refund: float, ttl_sec: int) -> None:
        if refund <= 0:
            return
        try:
            await self._redis.eval(TOKEN_BUCKET_REFUND_LUA, 1, key, capacity, refund, ttl_sec)
        except Exception as exc:
            logger.warning("redis_fallback_active op=token_bucket_refund key=%s err=%s", key, exc)
            await self._fallback.token_bucket_refund(key, capacity, refund, ttl_sec)
