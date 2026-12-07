"""Anthropic Direct Driven Adapter (handles top-level system & strict alternating turns)."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from llm_gateway.domain.ast import (
    CanonicalMessage,
    CanonicalResponse,
    TextBlock,
    ThinkingBlock,
    TokenUsage,
    ToolResultBlock,
    ToolUseBlock,
)
from llm_gateway.resilience.error_normalizer import ProviderErrorNormalizer


class AnthropicAdapter:
    provider_name = "anthropic"
    model_family = "anthropic"

    def __init__(self, api_key: str | None = None, client: Any = None) -> None:
        self._api_key = api_key
        self._client = client

    def _get_client(self, connect_timeout_sec: float, read_timeout_sec: float) -> Any:
        if self._client is not None:
            return self._client
        try:
            import httpx
            from anthropic import AsyncAnthropic  # pyright: ignore[reportMissingImports,reportAttributeAccessIssue]
        except ImportError as exc:
            raise ImportError(
                "Anthropic adapter requires 'anthropic' and 'httpx'. "
                "Install with: pip install llm-resilience-gateway[anthropic]"
            ) from exc
        timeout = httpx.Timeout(connect=connect_timeout_sec, read=read_timeout_sec, write=10.0, pool=5.0)
        return AsyncAnthropic(api_key=self._api_key, timeout=timeout, max_retries=0)

    @staticmethod
    def translate_messages(messages: list[CanonicalMessage]) -> tuple[str, list[dict[str, Any]]]:
        """Extracts system blocks to top-level and merges consecutive same-role turns (Day 27)."""
        system_parts: list[str] = []
        wire_msgs: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.plain_text())
                continue

            role = "user" if msg.role in {"user", "tool"} else "assistant"
            content_blocks: list[dict[str, Any]] = []
            for block in msg.blocks:
                if isinstance(block, TextBlock):
                    content_blocks.append({"type": "text", "text": block.text})
                elif isinstance(block, ThinkingBlock) and block.signature:
                    content_blocks.append(
                        {"type": "thinking", "thinking": block.text, "signature": block.signature}
                    )
                elif isinstance(block, ToolUseBlock):
                    content_blocks.append(
                        {
                            "type": "tool_use",
                            "id": block.call_id,
                            "name": block.name,
                            "input": block.arguments,
                        }
                    )
                elif isinstance(block, ToolResultBlock):
                    content_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.call_id,
                            "content": block.content,
                            "is_error": block.is_error,
                        }
                    )

            if not content_blocks:
                continue
            if wire_msgs and wire_msgs[-1]["role"] == role:
                wire_msgs[-1]["content"].extend(content_blocks)
            else:
                wire_msgs.append({"role": role, "content": content_blocks})

        return "\n\n".join(system_parts), wire_msgs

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
        system_prompt, wire_msgs = self.translate_messages(messages)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": wire_msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if compiled_schema and "tool" in compiled_schema:
            kwargs["tools"] = [compiled_schema["tool"]]
            kwargs["tool_choice"] = compiled_schema["tool_choice"]
        elif tools:
            kwargs["tools"] = tools

        t0 = time.perf_counter()
        try:
            raw = await asyncio.wait_for(
                client.messages.create(**kwargs),
                timeout=ttft_timeout_sec + inter_chunk_timeout_sec,
            )
        except Exception as exc:
            raise ProviderErrorNormalizer.normalize(self.provider_name, model, exc) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        texts, tool_intents, thinking = [], [], []
        for blk in raw.content:
            btype = getattr(blk, "type", "")
            if btype == "text":
                texts.append(blk.text)
            elif btype == "thinking":
                thinking.append(ThinkingBlock(text=blk.thinking, signature=getattr(blk, "signature", None)))
            elif btype == "tool_use":
                if (
                    compiled_schema
                    and "tool" in compiled_schema
                    and blk.name == compiled_schema["tool"]["name"]
                ):
                    texts.append(json.dumps(blk.input))
                else:
                    tool_intents.append(ToolUseBlock(call_id=blk.id, name=blk.name, arguments=blk.input))

        usage = getattr(raw, "usage", None)
        finish_map = {"end_turn": "stop", "max_tokens": "length", "tool_use": "tool_calls"}
        return CanonicalResponse(
            text="\n".join(texts),
            provider=self.provider_name,
            model=getattr(raw, "model", model),
            finish_reason=finish_map.get(getattr(raw, "stop_reason", "end_turn"), "stop"),
            usage=TokenUsage(
                input_tokens=getattr(usage, "input_tokens", 0) or 0,
                output_tokens=getattr(usage, "output_tokens", 0) or 0,
                cached_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            ),
            tool_intents=tool_intents,
            thinking=thinking,
            ttft_ms=elapsed_ms,
            total_latency_ms=elapsed_ms,
        )
