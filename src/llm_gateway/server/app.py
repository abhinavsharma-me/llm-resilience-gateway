"""Optional Standalone FastAPI HTTP Server (Canonical + OpenAI-Compatible Proxy)."""
from __future__ import annotations

from typing import Any

from llm_gateway.domain.ast import CanonicalMessage, CanonicalRequest
from llm_gateway.domain.errors import NormalizedLLMError
from llm_gateway.gateway import LLMResilienceGateway
from llm_gateway.resilience.rate_limiter import RateLimitExceededError


def create_app(gateway: LLMResilienceGateway) -> Any:
    try:
        from fastapi import FastAPI, HTTPException, Request  # type: ignore
        from fastapi.responses import JSONResponse  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Standalone server requires FastAPI. Install with: pip install llm-resilience-gateway[server]"
        ) from exc

    app = FastAPI(title="LLM Resilience Gateway", version="0.1.0")

    @app.get("/v1/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "adapters": list(gateway.adapters.keys())}

    @app.get("/v1/circuits")
    async def circuits() -> dict[str, str]:
        states: dict[str, str] = {}
        for tier in gateway.config.tiers.values():
            for route in tier.routes:
                st = await gateway.circuit_breakers.get_state(route.provider, route.model)
                states[f"{route.provider}:{route.model}"] = st.value
        return states

    @app.post("/v1/complete")
    async def complete(req: CanonicalRequest) -> dict[str, Any]:
        try:
            resp = await gateway.complete(req)
            return resp.model_dump()
        except RateLimitExceededError as exc:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(max(1, exc.retry_after_ms // 1000))},
                content={"type": "about:blank", "title": "Rate Limit Exceeded", "detail": str(exc)},
            )
        except NormalizedLLMError as exc:
            headers = {"Retry-After": str(int(exc.retry_after_sec))} if exc.retry_after_sec else {}
            return JSONResponse(
                status_code=exc.http_status or 503,
                headers=headers,
                content={
                    "type": "about:blank",
                    "title": exc.error_class.value,
                    "detail": exc.message,
                    "provider": exc.provider,
                },
            )

    @app.post("/v1/chat/completions")
    async def openai_compatible_chat(request: Request) -> dict[str, Any]:
        """Drop-in OpenAI-compatible endpoint so any SDK can route through this gateway."""
        body = await request.json()
        tenant_id = request.headers.get("X-Tenant-Id", "default")
        tier = body.get("model", "tier1_reasoning")
        if tier not in gateway.config.tiers:
            tier = next(iter(gateway.config.tiers.keys()))

        canonical_msgs = [
            CanonicalMessage.text(m["role"], m.get("content", "")) for m in body.get("messages", [])
        ]
        req = CanonicalRequest(
            tenant_id=tenant_id,
            capability_tier=tier,
            messages=canonical_msgs,
            max_tokens=body.get("max_tokens", 1024),
            temperature=body.get("temperature", 0.0),
        )
        try:
            resp = await gateway.complete(req)
        except NormalizedLLMError as exc:
            raise HTTPException(status_code=exc.http_status or 503, detail=str(exc)) from exc

        return {
            "id": f"chatcmpl-gw-{resp.attempt_number}",
            "object": "chat.completion",
            "model": f"{resp.provider}/{resp.model}",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": resp.text},
                    "finish_reason": resp.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": resp.usage.input_tokens,
                "completion_tokens": resp.usage.output_tokens,
                "total_tokens": resp.usage.total_tokens,
            },
            "gateway_metadata": {
                "provider": resp.provider,
                "fallback_triggered": resp.fallback_triggered,
                "attempt_number": resp.attempt_number,
                "cost_usd": resp.cost_usd,
                "ttft_ms": resp.ttft_ms,
                "degradation_level": resp.degradation_level,
            },
        }

    return app
