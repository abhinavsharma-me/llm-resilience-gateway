"""OpenAI Direct Driven Adapter (supports OpenAI SDK or any OpenAI-compatible AsyncClient)."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from llm_gateway.domain.ast import (
    CanonicalMessage,
    CanonicalResponse,
    TextBlock,
    TokenUsage,
    ToolResultBlock,
    ToolUseBlock,
)
from llm_gateway.resilience.error_normalizer import ProviderErrorNormalizer


class OpenAIAdapter:
    provider_name = "openai"
    model_family = "openai"

    def __init__(self, api_key: str | None = None, base_url: str | None = None, client: Any = None) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._client = client

    def _get_client(self, connect_timeout_sec: float, read_timeout_sec: float) -> Any:
        if self._client is not None:
            return self._client
        try:
            import httpx
            import openai
        except ImportError as exc:
            raise ImportError(
                "OpenAI adapter requires 'openai' and 'httpx'. "
                "Install with: pip install llm-resilience-gateway[openai]"
            ) from exc
        timeout_cls: Any = getattr(openai, "Timeout", httpx.Timeout)
        timeout = timeout_cls(connect=connect_timeout_sec, read=read_timeout_sec, write=10.0, pool=5.0)
        return openai.AsyncOpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=timeout,
            max_retries=0,
        )

    @staticmethod
    def translate_messages(messages: list[CanonicalMessage]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in messages:
            # Strip ThinkingBlock when failing over from Anthropic/Gemini to OpenAI (Day 27)
            tool_calls = []
            text_parts = []
            for block in msg.blocks:
                if isinstance(block, TextBlock):
                    text_parts.append(block.text)
                elif isinstance(block, ToolUseBlock):
                    tool_calls.append(
                        {
                            "id": block.call_id,
                            "type": "function",
                            "function": {
                                "name": block.name,
                                "arguments": json.dumps(block.arguments),
                            },
                        }
                    )
                elif isinstance(block, ToolResultBlock):
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.call_id,
                            "content": block.content,
                        }
                    )
            if msg.role != "tool":
                entry: dict[str, Any] = {"role": msg.role, "content": "\n".join(text_parts)}
                if tool_calls:
                    entry["tool_calls"] = tool_calls
                out.append(entry)
        return out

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
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": self.translate_messages(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if compiled_schema:
            kwargs["response_format"] = compiled_schema
        if tools:
            kwargs["tools"] = tools

        t0 = time.perf_counter()
        try:
            raw = await asyncio.wait_for(
                client.chat.completions.create(**kwargs),
                timeout=ttft_timeout_sec + inter_chunk_timeout_sec,
            )
        except Exception as exc:
            raise ProviderErrorNormalizer.normalize(self.provider_name, model, exc) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        choice = raw.choices[0]
        tool_intents: list[ToolUseBlock] = []
        for tc in getattr(choice.message, "tool_calls", None) or []:
            args = (
                json.loads(tc.function.arguments)
                if isinstance(tc.function.arguments, str)
                else tc.function.arguments
            )
            tool_intents.append(ToolUseBlock(call_id=tc.id, name=tc.function.name, arguments=args))

        usage = getattr(raw, "usage", None)
        cached = 0
        if usage and getattr(usage, "prompt_tokens_details", None):
            cached = getattr(usage.prompt_tokens_details, "cached_tokens", 0) or 0

        return CanonicalResponse(
            text=choice.message.content or "",
            provider=self.provider_name,
            model=getattr(raw, "model", model),
            finish_reason=choice.finish_reason or "stop",
            usage=TokenUsage(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                cached_tokens=cached,
            ),
            tool_intents=tool_intents,
            ttft_ms=elapsed_ms,
            total_latency_ms=elapsed_ms,
        )
