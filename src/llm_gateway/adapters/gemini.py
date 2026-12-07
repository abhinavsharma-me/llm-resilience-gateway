"""Google Gemini / Vertex AI Driven Adapter (normalizes gRPC RESOURCE_EXHAUSTED / UNAVAILABLE)."""

from __future__ import annotations

import asyncio
import importlib
import time
from typing import Any

from llm_gateway.domain.ast import CanonicalMessage, CanonicalResponse, TokenUsage
from llm_gateway.resilience.error_normalizer import ProviderErrorNormalizer


class GeminiAdapter:
    provider_name = "gemini"
    model_family = "gemini"

    def __init__(self, api_key: str | None = None, client: Any = None) -> None:
        self._api_key = api_key
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            genai = importlib.import_module("google.genai")
        except ImportError as exc:
            raise ImportError(
                "Gemini adapter requires 'google-genai'. "
                "Install with: pip install llm-resilience-gateway[gemini]"
            ) from exc
        return genai.Client(api_key=self._api_key)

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
        client = self._get_client()
        system_inst = "\n\n".join(m.plain_text() for m in messages if m.role == "system")
        contents = [
            {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.plain_text()}]}
            for m in messages
            if m.role != "system"
        ]
        config: dict[str, Any] = {"max_output_tokens": max_tokens, "temperature": temperature}
        if system_inst:
            config["system_instruction"] = system_inst
        if compiled_schema:
            config.update(compiled_schema)

        t0 = time.perf_counter()
        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(
                    client.models.generate_content, model=model, contents=contents, config=config
                ),
                timeout=ttft_timeout_sec + inter_chunk_timeout_sec,
            )
        except Exception as exc:
            raise ProviderErrorNormalizer.normalize(self.provider_name, model, exc) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        usage = getattr(raw, "usage_metadata", None)
        return CanonicalResponse(
            text=getattr(raw, "text", "") or "",
            provider=self.provider_name,
            model=model,
            finish_reason="stop",
            usage=TokenUsage(
                input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
                output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
                cached_tokens=getattr(usage, "cached_content_token_count", 0) or 0,
            ),
            ttft_ms=elapsed_ms,
            total_latency_ms=elapsed_ms,
        )
