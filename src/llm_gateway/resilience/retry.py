"""Full Jitter Exponential Backoff & 10% Sliding-Window Retry Token Budget (Day 29)."""
from __future__ import annotations

import random
import time
from collections import deque


def full_jitter_delay(attempt: int, base_sec: float = 0.25, max_sec: float = 4.0) -> float:
    """AWS Builders' Library Full Jitter: U(0, min(T_max, T_base * 2^attempt))."""
    cap = min(max_sec, base_sec * (2 ** attempt))
    return random.uniform(0.0, cap)


class RetryBudget:
    """Sliding-window retry budget capping retries at <=10% of total traffic (Google SRE pattern)."""

    def __init__(
        self, ratio: float = 0.10, window_sec: float = 60.0, min_retries_per_min: int = 10
    ) -> None:
        self._ratio = ratio
        self._window_sec = window_sec
        self._min_retries = min_retries_per_min
        self._all_reqs: deque[float] = deque()
        self._retries: deque[float] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self._window_sec
        while self._all_reqs and self._all_reqs[0] < cutoff:
            self._all_reqs.popleft()
        while self._retries and self._retries[0] < cutoff:
            self._retries.popleft()

    def record_request(self) -> None:
        now = time.monotonic()
        self._prune(now)
        self._all_reqs.append(now)

    def can_retry(self) -> bool:
        now = time.monotonic()
        self._prune(now)
        allowed = max(self._min_retries, int(len(self._all_reqs) * self._ratio))
        if len(self._retries) < allowed:
            self._retries.append(now)
            return True
        return False

    @property
    def current_retry_ratio(self) -> float:
        now = time.monotonic()
        self._prune(now)
        if not self._all_reqs:
            return 0.0
        return len(self._retries) / len(self._all_reqs)
