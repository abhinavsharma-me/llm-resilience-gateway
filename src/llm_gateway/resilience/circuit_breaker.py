"""Distributed Sliding-Window Circuit Breaker (CLOSED -> OPEN -> HALF_OPEN -> RAMPING) (Day 30 & 34)."""

from __future__ import annotations

import random
import time
import uuid
from enum import Enum

from llm_gateway.config.schema import CircuitBreakerConfig
from llm_gateway.ports.store import StateStorePort
from llm_gateway.store.redis_keys import RedisKeys, RedisTTLs


class CBState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"
    RAMPING = "RAMPING"


class CircuitBreakerStore:
    """Tracks per-(provider, model) error rate and slow-call brownout rate."""

    RAMP_STAGES = (0.10, 0.25, 0.50, 1.00)

    def __init__(self, store: StateStorePort, config: CircuitBreakerConfig) -> None:
        self._store = store
        self._cfg = config
        self._opened_at: dict[tuple[str, str], float] = {}
        self._half_open_ok: dict[tuple[str, str], int] = {}
        self._ramp_stage: dict[tuple[str, str], int] = {}
        self._ramp_ok: dict[tuple[str, str], int] = {}

    async def get_state(self, provider: str, model: str) -> CBState:
        raw = await self._store.get(RedisKeys.cb_state(provider, model))
        if raw in CBState._value2member_map_:
            return CBState(raw)
        return CBState.CLOSED

    async def allow_request(self, provider: str, model: str) -> bool:
        state = await self.get_state(provider, model)
        key = (provider, model)
        now = time.monotonic()

        if state == CBState.CLOSED:
            return True

        if state == CBState.OPEN:
            opened_at = self._opened_at.get(key)
            if opened_at is None:
                raw_ts = await self._store.get(f"{RedisKeys.cb_state(provider, model)}:opened_at")
                if raw_ts is not None:
                    try:
                        # Stored as wall-clock epoch seconds for cross-process cooldown enforcement
                        elapsed = time.time() - float(raw_ts)
                        if elapsed >= self._cfg.open_cooldown_sec:
                            await self._set_state(provider, model, CBState.HALF_OPEN)
                            self._half_open_ok[key] = 0
                            return True
                        return False
                    except ValueError:
                        pass
                # State is OPEN without a local or distributed timestamp; anchor cooldown locally now
                self._opened_at[key] = now
                return False

            if now - opened_at >= self._cfg.open_cooldown_sec:
                await self._set_state(provider, model, CBState.HALF_OPEN)
                self._half_open_ok[key] = 0
                return True
            return False

        if state == CBState.HALF_OPEN:
            return True

        if state == CBState.RAMPING:
            idx = self._ramp_stage.get(key, 0)
            fraction = self.RAMP_STAGES[idx]
            return random.random() <= fraction

        return True

    async def record_outcome(
        self, provider: str, model: str, *, is_failure: bool, is_slow: bool = False
    ) -> CBState:
        state = await self.get_state(provider, model)
        key = (provider, model)
        now = time.time()

        if state == CBState.HALF_OPEN:
            if is_failure or is_slow:
                await self._trip_open(provider, model)
                return CBState.OPEN
            self._half_open_ok[key] = self._half_open_ok.get(key, 0) + 1
            if self._half_open_ok[key] >= self._cfg.half_open_probes_required:
                self._ramp_stage[key] = 0
                self._ramp_ok[key] = 0
                await self._set_state(provider, model, CBState.RAMPING)
                return CBState.RAMPING
            return CBState.HALF_OPEN

        if state == CBState.RAMPING:
            if is_failure:
                await self._trip_open(provider, model)
                return CBState.OPEN
            self._ramp_ok[key] = self._ramp_ok.get(key, 0) + 1
            if self._ramp_ok[key] >= 10:
                idx = self._ramp_stage.get(key, 0)
                if idx + 1 >= len(self.RAMP_STAGES):
                    await self._set_state(provider, model, CBState.CLOSED)
                    return CBState.CLOSED
                self._ramp_stage[key] = idx + 1
                self._ramp_ok[key] = 0
            return CBState.RAMPING

        # CLOSED state: record into sliding 30s ZSet window
        tag = "FAIL" if is_failure else ("SLOW" if is_slow else "OK")
        member = f"{tag}:{uuid.uuid4().hex[:8]}"
        members = await self._store.zadd_and_count(
            RedisKeys.cb_window(provider, model),
            member=member,
            score=now,
            window_sec=self._cfg.window_sec,
            ttl_sec=RedisTTLs.CB_WINDOW,
        )
        total = len(members)
        if total >= self._cfg.min_calls:
            fails = sum(1 for m in members if m.startswith("FAIL:"))
            slows = sum(1 for m in members if m.startswith("SLOW:"))
            if (fails / total) > self._cfg.fail_rate_threshold or (
                slows / total
            ) > self._cfg.slow_call_rate_threshold:
                await self._trip_open(provider, model)
                return CBState.OPEN

        return CBState.CLOSED

    async def force_open(self, provider: str, model: str) -> None:
        await self._trip_open(provider, model)

    async def force_close(self, provider: str, model: str) -> None:
        self._opened_at.pop((provider, model), None)
        await self._set_state(provider, model, CBState.CLOSED)

    async def _trip_open(self, provider: str, model: str) -> None:
        self._opened_at[(provider, model)] = time.monotonic()
        await self._store.set(
            f"{RedisKeys.cb_state(provider, model)}:opened_at",
            f"{time.time():.3f}",
            ttl_sec=RedisTTLs.CB_STATE,
        )
        await self._set_state(provider, model, CBState.OPEN)

    async def _set_state(self, provider: str, model: str, state: CBState) -> None:
        await self._store.set(RedisKeys.cb_state(provider, model), state.value, ttl_sec=RedisTTLs.CB_STATE)
