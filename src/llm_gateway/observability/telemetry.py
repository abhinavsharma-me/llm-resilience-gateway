"""OpenTelemetry GenAI Semantic Convention Instrumentation (Day 37 LLD §3.5).

Works seamlessly with opentelemetry-api when installed, and provides an in-memory
span recorder fallback so users and CI tests can inspect every gen_ai.* attribute.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

otel_trace: Any
try:
    from opentelemetry import trace as otel_trace
except ImportError:
    otel_trace = None


PROVIDER_TO_GEN_AI_SYSTEM = {
    "openai": "openai",
    "bedrock": "aws.bedrock",
    "anthropic": "anthropic",
    "gemini": "gcp.vertex_ai",
    "openrouter": "openrouter",
}


@dataclass
class RecordedSpan:
    name: str
    attributes: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value


class GatewayTelemetry:
    """Emits standardized gen_ai.* and gateway.* spans for every LLM attempt."""

    def __init__(self, service_name: str = "llm-resilience-gateway", record_local: bool = False) -> None:
        self._service_name = service_name
        self._tracer = otel_trace.get_tracer(service_name) if otel_trace else None
        self._record_local = record_local
        self.recorded_spans: list[RecordedSpan] = []

    @contextmanager
    def start_attempt_span(
        self,
        *,
        provider: str,
        request_model: str,
        tenant_id: str,
        workflow_id: str | None,
        capability_tier: str,
        attempt_number: int,
        fallback_triggered: bool,
    ) -> Iterator[RecordedSpan]:
        local_span = RecordedSpan(name="llm.complete")
        base_attrs: dict[str, str | int | bool] = {
            "gen_ai.system": PROVIDER_TO_GEN_AI_SYSTEM.get(provider, provider),
            "gen_ai.request.model": request_model,
            "gateway.tenant_id": tenant_id,
            "gateway.workflow_id": workflow_id or "",
            "gateway.capability_tier": capability_tier,
            "gateway.llm.attempt_number": attempt_number,
            "gateway.llm.fallback_triggered": fallback_triggered,
        }
        for k, v in base_attrs.items():
            local_span.set_attribute(k, v)

        if self._tracer is not None:
            with self._tracer.start_as_current_span("llm.complete") as otel_span:
                for k, v in base_attrs.items():
                    otel_span.set_attribute(k, v)
                try:
                    yield local_span
                except Exception as exc:
                    local_span.error = str(exc)
                    otel_span.record_exception(exc)
                    raise
                finally:
                    for k, v in local_span.attributes.items():
                        otel_span.set_attribute(k, v)
                    if self._record_local:
                        self.recorded_spans.append(local_span)
        else:
            try:
                yield local_span
            except Exception as exc:
                local_span.error = str(exc)
                raise
            finally:
                if self._record_local:
                    self.recorded_spans.append(local_span)
