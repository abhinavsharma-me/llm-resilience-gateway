"""p95-Delayed Hedged Request Executor for Tail-Latency Sensitive Calls (Day 31)."""
from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")


class HedgedExecutor:
    """Fires a secondary request only if primary exceeds p95 TTFT delay (~5% overhead)."""

    @staticmethod
    async def run(
        primary_fn: Callable[[], Awaitable[T]],
        secondary_fn: Callable[[], Awaitable[T]],
        p95_hedge_delay_sec: float,
    ) -> tuple[T, bool]:
        """Returns (result, secondary_won). Cancels the losing task immediately."""
        primary_task = asyncio.create_task(primary_fn())
        done, _ = await asyncio.wait({primary_task}, timeout=p95_hedge_delay_sec)
        if done:
            return primary_task.result(), False

        secondary_task = asyncio.create_task(secondary_fn())
        done, pending = await asyncio.wait(
            {primary_task, secondary_task}, return_when=asyncio.FIRST_COMPLETED
        )
        winner = next(iter(done))
        for p in pending:
            p.cancel()

        try:
            res = winner.result()
            return res, (winner is secondary_task)
        except Exception:
            # If the first-completed task raised an error, wait for the other task if still alive
            if pending:
                other = next(iter(pending))
                # Since we cancelled it above, only propagate if primary already failed
                raise
            raise
