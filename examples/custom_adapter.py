"""Example: Implementing a custom LLMProviderAdapter (e.g., self-hosted vLLM or Ollama)."""

from typing import Any

from llm_gateway import CanonicalMessage, CanonicalResponse, TokenUsage


class CustomVLLMAdapter:
    provider_name = "vllm_local"
    model_family = "open_weight"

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
        return CanonicalResponse(
            text="Served from self-hosted vLLM cluster",
            provider=self.provider_name,
            model=model,
            usage=TokenUsage(input_tokens=20, output_tokens=8),
            ttft_ms=42.0,
            total_latency_ms=85.0,
        )
