"""Unified Provider Error Normalizer across HTTP, gRPC, and Mid-Stream SSE/Bedrock Events (Day 28)."""
from __future__ import annotations

import asyncio
from typing import Any

from llm_gateway.domain.errors import ErrorClass, NormalizedLLMError


class ProviderErrorNormalizer:
    """Maps vendor-specific HTTP/gRPC/SSE exceptions into canonical ErrorClass values."""

    @staticmethod
    def normalize(provider: str, model: str, exc: Exception) -> NormalizedLLMError:
        if isinstance(exc, NormalizedLLMError):
            return exc

        if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError, OSError)):
            return NormalizedLLMError(
                provider=provider,
                model=model,
                error_class=ErrorClass.TRANSIENT_PROVIDER,
                http_status=504,
                vendor_code=type(exc).__name__,
                message=str(exc) or "Network or TTFT timeout",
            )

        # Extract common HTTP/gRPC/Bedrock attributes duck-typed without importing vendor SDKs
        http_status: int | None = getattr(exc, "status_code", None)
        response = getattr(exc, "response", None)
        if http_status is None and response is not None:
            if isinstance(response, dict):
                http_status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            else:
                http_status = getattr(response, "status_code", None)

        vendor_code = ProviderErrorNormalizer._extract_vendor_code(exc, response)
        retry_after = ProviderErrorNormalizer._extract_retry_after(exc, response)
        msg = str(exc)
        msg_lower = msg.lower()

        # 1. Rate Limit / Quota (HTTP 429, Bedrock ThrottlingException, Gemini RESOURCE_EXHAUSTED)
        if (
            http_status == 429
            or vendor_code in {
                "ThrottlingException",
                "ServiceQuotaExceededException",
                "RESOURCE_EXHAUSTED",
                "rate_limit_exceeded",
                "insufficient_quota",
            }
            or "throttl" in msg_lower
            or "resource_exhausted" in msg_lower
        ):
            return NormalizedLLMError(
                provider=provider,
                model=model,
                error_class=ErrorClass.RATE_LIMIT_QUOTA,
                http_status=http_status or 429,
                vendor_code=vendor_code,
                retry_after_sec=retry_after,
                message=msg,
            )

        # 2. Transient Provider Outages (500/502/503/504/529, Bedrock ModelStreamErrorException)
        if (
            (http_status is not None and http_status in {500, 502, 503, 504, 529})
            or vendor_code in {
                "ServiceUnavailableException",
                "InternalServerException",
                "ModelTimeoutException",
                "ModelStreamErrorException",
                "UNAVAILABLE",
                "DEADLINE_EXCEEDED",
                "overloaded_error",
                "server_error",
            }
        ):
            return NormalizedLLMError(
                provider=provider,
                model=model,
                error_class=ErrorClass.TRANSIENT_PROVIDER,
                http_status=http_status or 503,
                vendor_code=vendor_code,
                retry_after_sec=retry_after,
                message=msg,
            )

        # 3. Context-Length Overflow
        if (
            vendor_code in {"context_length_exceeded", "max_tokens_exceeded"}
            or "context_length_exceeded" in msg_lower
            or "maximum context length" in msg_lower
            or "too long" in msg_lower
            or "token limit" in msg_lower
        ):
            return NormalizedLLMError(
                provider=provider,
                model=model,
                error_class=ErrorClass.CONTEXT_OVERFLOW,
                http_status=http_status or 400,
                vendor_code=vendor_code,
                message=msg,
            )

        # 4. Capability / JSON Schema Dialect Mismatch
        if (
            "additionalproperties" in msg_lower
            or "unsupported schema" in msg_lower
            or "response_schema" in msg_lower
            or vendor_code == "capability_mismatch"
        ):
            return NormalizedLLMError(
                provider=provider,
                model=model,
                error_class=ErrorClass.CAPABILITY_MISMATCH,
                http_status=http_status or 400,
                vendor_code=vendor_code,
                message=msg,
            )

        # 5. Auth errors (401/403) -> treat as provider-scoped transient so independent backup creds serve traffic
        if http_status in {401, 403}:
            return NormalizedLLMError(
                provider=provider,
                model=model,
                error_class=ErrorClass.TRANSIENT_PROVIDER,
                http_status=http_status,
                vendor_code=vendor_code or "auth_error",
                message=f"Provider auth failure (page SRE to rotate key): {msg}",
            )

        # 6. Default: Non-Retryable Application Error (400 malformed payload, 499 cancel, safety refusal)
        return NormalizedLLMError(
            provider=provider,
            model=model,
            error_class=ErrorClass.NON_RETRYABLE_APP,
            http_status=http_status or 400,
            vendor_code=vendor_code,
            message=msg,
        )

    @staticmethod
    def _extract_vendor_code(exc: Exception, response: Any) -> str:
        code = getattr(exc, "code", None)
        if callable(code):
            try:
                code = str(code())
            except Exception:
                code = None
        if code:
            return str(code)
        if isinstance(response, dict):
            err = response.get("Error") or response.get("error") or {}
            if isinstance(err, dict) and err.get("Code"):
                return str(err["Code"])
            if isinstance(err, dict) and err.get("code"):
                return str(err["code"])
        return type(exc).__name__

    @staticmethod
    def _extract_retry_after(exc: Exception, response: Any) -> float | None:
        headers = getattr(response, "headers", None)
        if headers and isinstance(headers, dict):
            raw = headers.get("Retry-After") or headers.get("retry-after")
            if raw is not None:
                try:
                    return float(raw)
                except ValueError:
                    return None
        return getattr(exc, "retry_after_sec", None)
