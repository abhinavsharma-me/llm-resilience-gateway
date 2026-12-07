"""Driven Port for LLM Providers (Hexagonal Architecture)."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from llm_gateway.domain.ast import CanonicalMessage, CanonicalResponse


@runtime_checkable
class LLMProviderAdapter(Protocol):
    """Every built-in or user-defined LLM provider implements this Protocol."""

    provider_name: str
    model_family: str  # "openai" | "anthropic" | "gemini" | "open_weight"

    async def complete(
        self,
        *,
        model: str,
        messages: list[CanonicalMessage],
        max_tokens: int,
        temperature: float,
        compiled_schema: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        connect_timeout_sec: float = 2.0,
        ttft_timeout_sec: float = 5.0,
        inter_chunk_timeout_sec: float = 5.0,
    ) -> CanonicalResponse:
        """Execute a single non-retried completion against the target provider."""
        ...
