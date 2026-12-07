"""Deterministic Fault-Injection Chaos Proxy for CI & Staging Failover Testing (Day 35)."""

from __future__ import annotations

import asyncio
from typing import Any


def create_chaos_proxy_app() -> Any:
    try:
        from fastapi import FastAPI, Response
    except ImportError as exc:
        raise ImportError(
            "Chaos proxy requires FastAPI. Install with: pip install llm-resilience-gateway[server]"
        ) from exc

    app = FastAPI(title="LLM Gateway Chaos Proxy")
    fault_mode: dict[str, str] = {"openai": "none", "bedrock": "none", "gemini": "none"}

    @app.post("/admin/fault/{provider}/{mode}")
    async def set_fault(provider: str, mode: str) -> dict[str, str]:
        fault_mode[provider] = mode
        return {"provider": provider, "mode": mode}

    @app.post("/{provider}/v1/chat/completions")
    async def mock_provider(provider: str) -> Any:
        mode = fault_mode.get(provider, "none")
        if mode == "429":
            return Response(content='{"error":"rate_limit"}', status_code=429, headers={"Retry-After": "15"})
        if mode == "blackhole":
            await asyncio.sleep(15.0)
        if mode == "503":
            return Response(content='{"error":"unavailable"}', status_code=503)
        if mode == "corrupt_json":
            return {"choices": [{"message": {"content": '{"risk_level":"HIGH", broken_json'}}]}
        return {
            "model": f"{provider}-mock",
            "choices": [
                {"message": {"content": '{"reasoning":"ok","risk_level":"LOW"}'}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
        }

    return app
