"""AWS Bedrock Converse Driven Adapter (normalizes HTTP & mid-stream ThrottlingException)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from llm_gateway.domain.ast import CanonicalMessage, CanonicalResponse, TokenUsage
from llm_gateway.resilience.error_normalizer import ProviderErrorNormalizer


class BedrockAdapter:
    provider_name = "bedrock"
    model_family = "anthropic"

    def __init__(self, region_name: str = "us-east-1", client: Any = None) -> None:
        self._region_name = region_name
        self._client = client

    def _get_client(self, connect_timeout_sec: float, read_timeout_sec: float) -> Any:
        if self._client is not None:
            return self._client
        try:
            import boto3
            from botocore.config import Config
        except ImportError as exc:
            raise ImportError(
                "Bedrock adapter requires 'boto3'. Install with: pip install llm-resilience-gateway[bedrock]"
            ) from exc
        cfg = Config(
            region_name=self._region_name,
            connect_timeout=connect_timeout_sec,
            read_timeout=read_timeout_sec,
            retries={"max_attempts": 1},  # Single-layer retry policy: Gateway owns retries!
        )
        return boto3.client("bedrock-runtime", config=cfg)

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
        client = self._get_client(connect_timeout_sec, inter_chunk_timeout_sec)
        system_blocks = [{"text": m.plain_text()} for m in messages if m.role == "system"]
        converse_msgs = [
            {
                "role": "user" if m.role in {"user", "tool"} else "assistant",
                "content": [{"text": m.plain_text()}],
            }
            for m in messages
            if m.role != "system"
        ]
        kwargs: dict[str, Any] = {
            "modelId": model,
            "messages": converse_msgs,
            "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
        }
        if system_blocks:
            kwargs["system"] = system_blocks

        t0 = time.perf_counter()
        try:
            # Offload synchronous boto3 call to thread pool so asyncio event loop never blocks (Day 4)
            raw = await asyncio.wait_for(
                asyncio.to_thread(client.converse, **kwargs),
                timeout=ttft_timeout_sec + inter_chunk_timeout_sec,
            )
        except Exception as exc:
            raise ProviderErrorNormalizer.normalize(self.provider_name, model, exc) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        content_list = raw.get("output", {}).get("message", {}).get("content", [])
        text = "\n".join(c.get("text", "") for c in content_list if "text" in c)
        usage = raw.get("usage", {})
        stop_reason = raw.get("stopReason", "end_turn")
        finish_reason = "length" if stop_reason == "max_tokens" else "stop"

        return CanonicalResponse(
            text=text,
            provider=self.provider_name,
            model=model,
            finish_reason=finish_reason,
            usage=TokenUsage(
                input_tokens=usage.get("inputTokens", 0),
                output_tokens=usage.get("outputTokens", 0),
                cached_tokens=usage.get("cacheReadInputTokens", 0),
            ),
            ttft_ms=elapsed_ms,
            total_latency_ms=elapsed_ms,
        )
