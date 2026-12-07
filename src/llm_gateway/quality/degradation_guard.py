"""Sub-Millisecond Silent Model Degradation Guard for HTTP 200 OK Garbage (Day 32 & 37)."""

from __future__ import annotations

import re
import zlib


class SilentDegradationGuard:
    """Detects empty completions, mid-JSON truncation, and degenerate repetition loops in <1ms."""

    _REPETITION_RE = re.compile(r"(.{15,80})\1{4,}")

    @classmethod
    def check(
        cls,
        text: str,
        finish_reason: str,
        *,
        min_chars: int = 2,
        has_tool_intents: bool = False,
    ) -> str | None:
        if has_tool_intents:
            return None

        stripped = (text or "").strip()
        if len(stripped) < min_chars:
            return "EMPTY_COMPLETION"

        if finish_reason == "length":
            return "TRUNCATED_MAX_TOKENS"

        if cls._REPETITION_RE.search(stripped):
            return "REPETITION_LOOP"

        # Low zlib compression ratio on long text indicates degenerate repetition
        if len(stripped) >= 400:
            raw_bytes = stripped.encode("utf-8")
            ratio = len(zlib.compress(raw_bytes)) / len(raw_bytes)
            if ratio < 0.12:
                return "LOW_ENTROPY_REPETITION"

        return None
