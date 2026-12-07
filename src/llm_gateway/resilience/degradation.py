"""4-Level Graceful Degradation & Gradual Recovery Ramp-Up Controller (Day 34)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import ClassVar

from llm_gateway.domain.ast import CanonicalRequest, CanonicalResponse
from llm_gateway.domain.errors import ErrorClass, NormalizedLLMError


class GradualRampController:
    """Ramps traffic 10% -> 25% -> 50% -> 100% after provider recovery to avoid thundering herds."""

    STAGES: ClassVar[tuple[float, ...]] = (0.10, 0.25, 0.50, 1.00)

    def __init__(self, successes_per_stage: int = 20) -> None:
        self._stage_idx = 0
        self._consecutive_ok = 0
        self._successes_per_stage = successes_per_stage

    @property
    def traffic_fraction(self) -> float:
        return self.STAGES[self._stage_idx]

    def record_outcome(self, ok: bool) -> None:
        if not ok:
            self._stage_idx = 0
            self._consecutive_ok = 0
            return
        self._consecutive_ok += 1
        if self._consecutive_ok >= self._successes_per_stage and self._stage_idx < len(self.STAGES) - 1:
            self._stage_idx += 1
            self._consecutive_ok = 0


class GracefulDegradationHandler:
    """Handles Failure Scenario #4 (All 5 LLM Providers Down) via Level 1/2/3 fallbacks."""

    def __init__(
        self,
        level1_hook: Callable[[CanonicalRequest], Awaitable[str | None]] | None = None,
        level2_defer_hook: Callable[[CanonicalRequest], Awaitable[str | None]] | None = None,
    ) -> None:
        self._level1_hook = level1_hook
        self._level2_defer_hook = level2_defer_hook

    async def handle_all_providers_down(self, req: CanonicalRequest) -> CanonicalResponse:
        # Level 1: Cached / Heuristic / Deterministic Retrieval Fallback
        if self._level1_hook is not None:
            fallback_text = await self._level1_hook(req)
            if fallback_text is not None:
                return CanonicalResponse(
                    text=fallback_text,
                    provider="degraded_level1",
                    model="deterministic_fallback",
                    finish_reason="degraded",
                    degradation_level=1,
                    fallback_triggered=True,
                )

        # Level 2: Async Store-and-Forward Queue Deferral (e.g., Temporal / SQS)
        if req.workload_class == "batch" and self._level2_defer_hook is not None:
            job_id = await self._level2_defer_hook(req)
            if job_id is not None:
                return CanonicalResponse(
                    text=f"Deferred to async holding queue (job_id={job_id})",
                    provider="degraded_level2",
                    model="async_queue_deferral",
                    finish_reason="deferred",
                    degradation_level=2,
                    fallback_triggered=True,
                    raw_metadata={"deferred_job_id": job_id},
                )

        # Level 3: Clean Maintenance Fast-Fail (RFC 9457 503 + Retry-After)
        raise NormalizedLLMError(
            provider="gateway",
            model=req.capability_tier,
            error_class=ErrorClass.ALL_PROVIDERS_DOWN,
            http_status=503,
            vendor_code="ALL_PROVIDERS_DOWN",
            retry_after_sec=60.0,
            message="All compliant LLM providers are currently unavailable. Retry after 60s.",
        )
