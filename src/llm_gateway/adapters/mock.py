"""Deterministic Fault-Injecting Mock Adapter for Local Dev, Unit Tests & CI Chaos Suites."""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from llm_gateway.domain.ast import CanonicalMessage, CanonicalResponse, TokenUsage
from llm_gateway.resilience.error_normalizer import ProviderErrorNormalizer


class MockProviderAdapter:
    """Configurable adapter supporting latency simulation, fault injection, and scripted outputs."""

    def __init__(
        self,
        provider_name: str,
        model_family: str = "openai",
        *,
        response_text: str = "Mock response",
        latency_ms: float = 15.0,
        fault_mode: str = "none",  # "none" | "503" | "429" | "blackhole" | "400_app" | "context_overflow" | "corrupt_json" | "repetition" | "empty"
        scripted_fn: Callable[[list[CanonicalMessage], str], str] | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.model_family = model_family
        self.response_text = response_text
        self.latency_ms = latency_ms
        self.fault_mode = fault_mode
        self.scripted_fn = scripted_fn
        self.call_count = 0
        self.last_messages: list[CanonicalMessage] = []
        self.last_compiled_schema: dict[str, Any] | None = None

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
        self.call_count += 1
        self.last_messages = messages
        self.last_compiled_schema = compiled_schema
        t0 = time.perf_counter()

        if self.fault_mode == "blackhole":
            await asyncio.sleep(ttft_timeout_sec + 5.0)

        if self.latency_ms > 0:
            await asyncio.sleep(self.latency_ms / 1000.0)

        if self.fault_mode == "503":
            exc = RuntimeError("Service Unavailable")
            setattr(exc, "status_code", 503)
            raise ProviderErrorNormalizer.normalize(self.provider_name, model, exc)

        if self.fault_mode == "429":
            exc = RuntimeError("ThrottlingException: rate limit exceeded")
            setattr(exc, "status_code", 429)
            setattr(exc, "retry_after_sec", 15.0)
            raise ProviderErrorNormalizer.normalize(self.provider_name, model, exc)

        if self.fault_mode == "400_app":
            exc = ValueError("Invalid parameter: max_tokens must be positive")
            setattr(exc, "status_code", 400)
            raise ProviderErrorNormalizer.normalize(self.provider_name, model, exc)

        if self.fault_mode == "context_overflow":
            exc = RuntimeError("context_length_exceeded: maximum context length reached")
            setattr(exc, "status_code", 400)
            raise ProviderErrorNormalizer.normalize(self.provider_name, model, exc)

        if self.fault_mode == "corrupt_json":
            text = '{"risk_level": "HIGH", broken_json'
        elif self.fault_mode == "repetition":
            text = "clause 4.2 indemnity applies; " * 12
        elif self.fault_mode == "empty":
            text = "   "
        elif self.scripted_fn is not None:
            text = self.scripted_fn(messages, model)
        else:
            text = self.response_text

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        in_tok = max(1, sum(len(m.plain_text()) for m in messages) // 4)
        out_tok = max(1, len(text) // 4)
        return CanonicalResponse(
            text=text,
            provider=self.provider_name,
            model=model,
            finish_reason="stop",
            usage=TokenUsage(input_tokens=in_tok, output_tokens=out_tok),
            ttft_ms=elapsed_ms,
            total_latency_ms=elapsed_ms,
        )
