"""p95-Delayed Hedged Request Executor for Tail-Latency Sensitive Calls (Day 31)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import TypeVar

T = TypeVar("T")


class HedgedExecutor:
    """Fires a secondary request only if primary exceeds p95 TTFT delay (~5% overhead)."""

    @staticmethod
    async def _run_awaitable(fn: Callable[[], Awaitable[T]]) -> T:
        return await fn()

    @staticmethod
    async def _cancel_and_drain(task: asyncio.Task[T]) -> None:
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task

    @staticmethod
    async def run(
        primary_fn: Callable[[], Awaitable[T]],
        secondary_fn: Callable[[], Awaitable[T]],
        p95_hedge_delay_sec: float,
    ) -> tuple[T, bool]:
        """Returns (result, secondary_won). Cancels the losing task immediately on first success."""
        primary_task: asyncio.Task[T] = asyncio.create_task(HedgedExecutor._run_awaitable(primary_fn))
        done, _ = await asyncio.wait({primary_task}, timeout=p95_hedge_delay_sec)
        if done:
            return primary_task.result(), False

        secondary_task: asyncio.Task[T] = asyncio.create_task(HedgedExecutor._run_awaitable(secondary_fn))
        done, pending = await asyncio.wait(
            {primary_task, secondary_task}, return_when=asyncio.FIRST_COMPLETED
        )
        winner = next(iter(done))

        # Only cancel the in-flight sibling if the first finisher actually succeeded.
        if winner.exception() is None:
            for p in pending:
                await HedgedExecutor._cancel_and_drain(p)
            return winner.result(), (winner is secondary_task)

        # First finisher failed: let the sibling finish if it is still running.
        if pending:
            other = next(iter(pending))
            res = await other
            return res, (other is secondary_task)

        # Both finished simultaneously and winner failed; check the other task if present.
        for task in done:
            if task is not winner and task.exception() is None:
                return task.result(), (task is secondary_task)

        return winner.result(), (winner is secondary_task)
