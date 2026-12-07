"""Optional Standalone FastAPI HTTP Server (Canonical + OpenAI-Compatible Proxy)."""

from __future__ import annotations

import hmac
import logging
import os
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from llm_gateway.adapters import (
    AnthropicAdapter,
    BedrockAdapter,
    GeminiAdapter,
    MockProviderAdapter,
    OpenAIAdapter,
    OpenRouterAdapter,
)
from llm_gateway.config.schema import GatewayConfig, load_config_from_yaml
from llm_gateway.domain.ast import CanonicalMessage, CanonicalRequest
from llm_gateway.domain.errors import NormalizedLLMError
from llm_gateway.gateway import LLMResilienceGateway
from llm_gateway.ports.store import StateStorePort
from llm_gateway.resilience.rate_limiter import RateLimitExceededError
from llm_gateway.store.memory_store import InMemoryStateStore
from llm_gateway.store.redis_store import ResilientRedisStateStore

if TYPE_CHECKING:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
else:
    try:
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse
    except ImportError:  # pragma: no cover - optional server extra
        FastAPI = None
        Request = Any
        JSONResponse = Any

logger = logging.getLogger(__name__)


def _load_gateway_config_from_env() -> GatewayConfig:
    """Load GatewayConfig from LLM_GATEWAY_CONFIG or fallback default."""
    cfg_path = os.getenv("LLM_GATEWAY_CONFIG")
    if cfg_path:
        return load_config_from_yaml(cfg_path)
    default_cfg = Path("config/gateway.example.yaml")
    if default_cfg.exists():
        return load_config_from_yaml(default_cfg)
    return GatewayConfig.from_dict({"tiers": {"tier1_reasoning": {"routes": []}}})


def _build_state_store_from_env(config: GatewayConfig) -> StateStorePort:
    """Create ResilientRedisStateStore when REDIS_URL is configured and available."""
    redis_url = os.getenv("REDIS_URL") or config.redis_url
    if not redis_url:
        return InMemoryStateStore()
    try:
        import redis.asyncio as aioredis  # pyright: ignore[reportMissingImports]

        client = aioredis.from_url(redis_url, socket_timeout=0.05, socket_connect_timeout=0.5)
        return ResilientRedisStateStore(client)
    except Exception as exc:
        logger.warning("redis_init_fallback_memory url=%s err=%s", redis_url, exc)
        return InMemoryStateStore()


def build_gateway_from_env() -> LLMResilienceGateway:
    """Bootstrap an LLMResilienceGateway from environment variables for standalone deployment."""
    config = _load_gateway_config_from_env()
    store = _build_state_store_from_env(config)
    gateway = LLMResilienceGateway(config, store=store)

    if os.getenv("OPENAI_API_KEY"):
        gateway.register_adapter(
            OpenAIAdapter(api_key=os.environ["OPENAI_API_KEY"], base_url=os.getenv("OPENAI_BASE_URL"))
        )
    if os.getenv("ANTHROPIC_API_KEY"):
        gateway.register_adapter(AnthropicAdapter(api_key=os.environ["ANTHROPIC_API_KEY"]))
    if os.getenv("GEMINI_API_KEY"):
        gateway.register_adapter(GeminiAdapter(api_key=os.environ["GEMINI_API_KEY"]))
    if os.getenv("OPENROUTER_API_KEY"):
        gateway.register_adapter(OpenRouterAdapter(api_key=os.environ["OPENROUTER_API_KEY"]))
    if os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION"):
        region = os.getenv("AWS_REGION") or os.environ["AWS_DEFAULT_REGION"]
        gateway.register_adapter(BedrockAdapter(region_name=region))
    if os.getenv("LLM_GATEWAY_ENABLE_MOCK", "").lower() in {"1", "true", "yes"}:
        gateway.register_adapter(MockProviderAdapter("openai", "openai"))

    return gateway


def _parse_api_keys(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [k.strip() for k in raw.split(",") if k.strip()]


def _is_authorized(auth_header: str | None, valid_keys: list[str]) -> bool:
    if not valid_keys:
        return True
    if not auth_header or not auth_header.startswith("Bearer "):
        return False
    token = auth_header[7:].strip()
    return any(hmac.compare_digest(token, k) for k in valid_keys)


def create_app(gateway: LLMResilienceGateway | None = None) -> Any:
    """Create the FastAPI ASGI application for standalone or factory execution."""
    if FastAPI is None:
        raise ImportError(
            "Standalone server requires FastAPI. Install with: pip install llm-resilience-gateway[server]"
        )

    active_gateway = gateway or build_gateway_from_env()
    valid_api_keys = _parse_api_keys(os.getenv("LLM_GATEWAY_API_KEYS"))
    app = FastAPI(title="LLM Resilience Gateway", version="0.1.0")

    def _error_response(exc: Exception) -> JSONResponse:
        if isinstance(exc, RateLimitExceededError):
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(max(1, exc.retry_after_ms // 1000))},
                content={"type": "about:blank", "title": "Rate Limit Exceeded", "detail": str(exc)},
            )
        if isinstance(exc, NormalizedLLMError):
            headers = {"Retry-After": str(int(exc.retry_after_sec))} if exc.retry_after_sec else {}
            return JSONResponse(
                status_code=exc.http_status or 503,
                headers=headers,
                content={
                    "type": "about:blank",
                    "title": exc.error_class.value,
                    "detail": exc.message,
                    "provider": exc.provider,
                    "model": exc.model,
                    "code": exc.vendor_code,
                },
            )
        return JSONResponse(
            status_code=500,
            content={"type": "about:blank", "title": "Internal Gateway Error", "detail": str(exc)},
        )

    @app.middleware("http")
    async def request_context_and_auth_middleware(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex
        start = time.monotonic()

        if request.url.path not in {"/v1/health", "/v1/ready"} and not _is_authorized(
            request.headers.get("Authorization"), valid_api_keys
        ):
            resp = JSONResponse(
                status_code=401,
                content={
                    "type": "about:blank",
                    "title": "Unauthorized",
                    "detail": "Invalid or missing bearer token",
                },
            )
            resp.headers["X-Request-Id"] = request_id
            return resp

        response = await call_next(request)
        elapsed_ms = (time.monotonic() - start) * 1000.0
        response.headers["X-Request-Id"] = request_id
        response.headers["X-Gateway-Latency-Ms"] = f"{elapsed_ms:.2f}"
        return response

    @app.get("/v1/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "adapters": sorted(active_gateway.adapters.keys())}

    @app.get("/v1/ready")
    async def ready() -> Any:
        if not active_gateway.adapters:
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "reason": "no_adapters_registered"},
            )
        return {"status": "ready", "adapters": sorted(active_gateway.adapters.keys())}

    @app.get("/v1/circuits")
    async def circuits() -> dict[str, str]:
        states: dict[str, str] = {}
        for tier in active_gateway.config.tiers.values():
            for route in tier.routes:
                st = await active_gateway.circuit_breakers.get_state(route.provider, route.model)
                states[f"{route.provider}:{route.model}"] = st.value
        return states

    @app.post("/v1/complete")
    async def complete(req: CanonicalRequest) -> Any:
        try:
            resp = await active_gateway.complete(req)
            return resp.model_dump()
        except (RateLimitExceededError, NormalizedLLMError) as exc:
            return _error_response(exc)

    @app.post("/v1/chat/completions")
    async def openai_compatible_chat(request: Request) -> Any:
        """Drop-in OpenAI-compatible endpoint so any SDK can route through this gateway."""
        try:
            body = await request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={
                    "type": "about:blank",
                    "title": "Bad Request",
                    "detail": f"Invalid JSON body: {exc}",
                },
            )

        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            return JSONResponse(
                status_code=400,
                content={
                    "type": "about:blank",
                    "title": "Bad Request",
                    "detail": "'messages' list is required",
                },
            )

        tenant_id = request.headers.get("X-Tenant-Id", "default")
        tier = str(body.get("model", "tier1_reasoning"))
        if tier not in active_gateway.config.tiers and active_gateway.config.tiers:
            tier = next(iter(active_gateway.config.tiers.keys()))

        canonical_msgs: list[CanonicalMessage] = []
        for msg in body["messages"]:
            role = msg.get("role", "user")
            if role not in {"system", "user", "assistant", "tool"}:
                role = "user"
            content = msg.get("content") or ""
            canonical_msgs.append(CanonicalMessage.text(role, str(content)))

        req_caps: list[str] = []
        tools = body.get("tools") or []
        if tools:
            req_caps.append("tools")
        resp_fmt = body.get("response_format") or {}
        if isinstance(resp_fmt, dict) and resp_fmt.get("type") in {"json_object", "json_schema"}:
            req_caps.append("json_schema")

        req = CanonicalRequest(
            tenant_id=tenant_id,
            workflow_id=request.headers.get("X-Workflow-Id"),
            thread_id=request.headers.get("X-Thread-Id"),
            capability_tier=tier,
            messages=canonical_msgs,
            max_tokens=int(body.get("max_tokens", 1024)),
            temperature=float(body.get("temperature", 0.0)),
            tools=tools,
            required_capabilities=req_caps,
            allow_hedging=request.headers.get("X-Allow-Hedging", "").lower() == "true",
        )
        try:
            resp = await active_gateway.complete(req)
        except (RateLimitExceededError, NormalizedLLMError) as exc:
            return _error_response(exc)

        message_payload: dict[str, Any] = {"role": "assistant", "content": resp.text}
        if resp.tool_intents:
            import json as _json

            message_payload["tool_calls"] = [
                {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": _json.dumps(tc.arguments)},
                }
                for tc in resp.tool_intents
            ]

        return {
            "id": f"chatcmpl-gw-{resp.attempt_number}",
            "object": "chat.completion",
            "model": f"{resp.provider}/{resp.model}",
            "choices": [
                {
                    "index": 0,
                    "message": message_payload,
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
                "coalesced": resp.coalesced,
                "hedged_winner": resp.hedged_winner,
            },
        }

    return app
