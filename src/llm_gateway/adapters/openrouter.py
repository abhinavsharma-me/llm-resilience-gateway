"""OpenRouter Driven Adapter (OpenAI-compatible multi-model open-weight aggregator)."""

from __future__ import annotations

from typing import Any

from .openai import OpenAIAdapter


class OpenRouterAdapter(OpenAIAdapter):
    provider_name = "openrouter"
    model_family = "open_weight"

    def __init__(self, api_key: str | None = None, client: Any = None) -> None:
        super().__init__(api_key=api_key, base_url="https://openrouter.ai/api/v1", client=client)
