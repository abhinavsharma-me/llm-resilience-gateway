"""LLMResilienceGateway — Complete 6-Stage Multi-Provider Orchestrator Facade (Day 37 LLD).

Pipeline Stages:
  1. Rate Limit (Tenant TPM) + Cost Budget + Singleflight Coalescing
  2. Hard Compliance Filter + Circuit Breaker Check + Acyclic visited_routes
  3. Multi-Objective Utility Scorer + Prompt Adapter + Canonical Schema Compiler
  4. Per-Provider Bulkhead + Layered Timeouts + p95-Delayed Hedged Execution
  5. Error Normalizer + Silent Degradation Guard + 1x Local Schema Repair + Context-Overflow Recovery
  6. Emit OpenTelemetry GenAI Span + Reconcile Actual Tokens + Update EWMA & CB
"""

from __future__ import annotations

import asyncio
import functools
import time
from typing import Any

from llm_gateway.config.schema import GatewayConfig, RouteConfig, TierConfig
from llm_gateway.domain.ast import CanonicalMessage, CanonicalRequest, CanonicalResponse
from llm_gateway.domain.errors import ErrorClass, NormalizedLLMError
from llm_gateway.observability.telemetry import GatewayTelemetry
from llm_gateway.ports.adapter import LLMProviderAdapter
from llm_gateway.ports.store import StateStorePort
from llm_gateway.quality.degradation_guard import SilentDegradationGuard
from llm_gateway.quality.prompt_adapter import PromptAdapterRegistry
from llm_gateway.quality.schema_compiler import SchemaCompiler
from llm_gateway.resilience.bulkhead import BulkheadFullError, BulkheadPool
from llm_gateway.resilience.circuit_breaker import CircuitBreakerStore
from llm_gateway.resilience.degradation import GracefulDegradationHandler
from llm_gateway.resilience.error_normalizer import ProviderErrorNormalizer
from llm_gateway.resilience.rate_limiter import RateLimiterStore, RateLimitExceededError
from llm_gateway.resilience.retry import RetryBudget, full_jitter_delay
from llm_gateway.resilience.singleflight import SingleflightCoalescer
from llm_gateway.routing.compliance import CompliancePolicyFilter
from llm_gateway.routing.hedged import HedgedExecutor
from llm_gateway.routing.scorer import MultiObjectiveScorer
from llm_gateway.store.memory_store import InMemoryStateStore


class LLMResilienceGateway:
    """Embeddable Multi-Provider LLM Resilience Gateway (Hexagonal Facade)."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        adapters: dict[str, LLMProviderAdapter] | None = None,
        store: StateStorePort | None = None,
        degradation_handler: GracefulDegradationHandler | None = None,
        telemetry: GatewayTelemetry | None = None,
    ) -> None:
        self.config = config
        self.store: StateStorePort = store or InMemoryStateStore()
        self.adapters: dict[str, LLMProviderAdapter] = dict(adapters or {})

        self.circuit_breakers = CircuitBreakerStore(self.store, config.circuit_breaker)
        self.bulkheads = BulkheadPool()
        self.rate_limiter = RateLimiterStore(self.store, config.rate_limit)
        self.retry_budget = RetryBudget(
            ratio=config.rate_limit.retry_budget_ratio,
            window_sec=config.rate_limit.retry_budget_window_sec,
            min_retries_per_min=config.rate_limit.retry_budget_min_per_min,
        )
        self.singleflight = SingleflightCoalescer(self.store)
        self.compliance_filter = CompliancePolicyFilter(self.circuit_breakers)
        self.scorer = MultiObjectiveScorer(
            self.store,
            ewma_alpha=config.ewma_alpha,
            sticky_session_bonus=config.sticky_session_bonus,
        )
        self.degradation_handler = degradation_handler or GracefulDegradationHandler()
        self.telemetry = telemetry or GatewayTelemetry(service_name=config.service_name)

        # Configure per-provider semaphore bulkheads from declarative routes
        for tier in config.tiers.values():
            for route in tier.routes:
                self.bulkheads.configure(route.provider, route.bulkhead_concurrency)

    def register_adapter(self, adapter: LLMProviderAdapter) -> None:
        """Plug in any custom LLMProviderAdapter (OpenAI, Bedrock, vLLM, Ollama, Mock)."""
        self.adapters[adapter.provider_name] = adapter

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        """Execute a CanonicalRequest through all 6 gateway resilience stages."""
        if req.capability_tier not in self.config.tiers:
            raise NormalizedLLMError(
                provider="gateway",
                model=req.capability_tier,
                error_class=ErrorClass.NON_RETRYABLE_APP,
                http_status=400,
                vendor_code="unknown_tier",
                message=f"Unknown capability_tier '{req.capability_tier}'",
            )

        estimated_in = req.estimate_input_tokens()
        estimated_total = estimated_in + min(req.max_tokens, 1000)

        # STAGE 1A: Tenant TPM Rate Limit Check (Atomic Token Bucket)
        allowed, retry_after_ms = await self.rate_limiter.check_tenant_tpm(req.tenant_id, estimated_total)
        if not allowed:
            raise RateLimitExceededError(scope=f"tenant:{req.tenant_id}", retry_after_ms=retry_after_ms)

        self.retry_budget.record_request()

        # STAGE 1B: Singleflight Coalescing (keyed by tenant_id + acl_group_hash + prompt_hash)
        if req.allow_singleflight:
            resp, coalesced = await self.singleflight.execute(
                tenant_id=req.tenant_id,
                acl_group_hash=req.acl_group_hash,
                prompt_hash=req.prompt_fingerprint(),
                fn=lambda: self._execute_pipeline(req, estimated_in, estimated_total),
            )
            if coalesced:
                return resp.model_copy(update={"coalesced": True})
            return resp

        return await self._execute_pipeline(req, estimated_in, estimated_total)

    async def _execute_pipeline(
        self, req: CanonicalRequest, estimated_in: int, estimated_total: int
    ) -> CanonicalResponse:
        tier_cfg = self.config.tiers[req.capability_tier]
        deadline_at = time.monotonic() + (tier_cfg.timeouts.total_ms / 1000.0)
        visited_routes: set[tuple[str, str]] = set()
        active_tier = req.capability_tier
        candidate_pool = list(tier_cfg.routes)

        # Pre-flight context budget check -> optionally route to long-context overflow tier
        if tier_cfg.context_overflow_target and tier_cfg.context_overflow_target in self.config.tiers:
            max_tier_ctx = max((r.context_limit for r in candidate_pool), default=0)
            if estimated_in + req.max_tokens > max_tier_ctx:
                active_tier = tier_cfg.context_overflow_target
                tier_cfg = self.config.tiers[active_tier]
                candidate_pool = list(tier_cfg.routes)

        attempt = 0
        last_error: NormalizedLLMError | None = None

        while attempt < tier_cfg.max_fallback_hops:
            if time.monotonic() >= deadline_at:
                break

            # STAGE 2: Hard Compliance Filter + Circuit Breaker Check + Visited Routes
            eligible = await self.compliance_filter.filter_candidates(
                req=req,
                tier_cfg=tier_cfg,
                routes=candidate_pool,
                visited_routes=visited_routes,
                estimated_input_tokens=estimated_in,
                active_tier=active_tier,
            )
            # Filter to routes that have a registered adapter
            eligible = [r for r in eligible if r.provider in self.adapters]
            if not eligible:
                break

            # STAGE 3: Multi-Objective Utility Scoring (EWMA TTFT + Cost + Quality + Session Affinity)
            ranked = await self.scorer.rank_routes(
                routes=eligible,
                weights=tier_cfg.weights,
                estimated_input_tokens=estimated_in,
                max_tokens=req.max_tokens,
                thread_id=req.thread_id,
            )

            # Check predictive provider quota; skip saturated provider if healthy backup exists
            primary_route = ranked[0]
            for r in ranked:
                if await self.rate_limiter.check_provider_quota(r, estimated_total):
                    primary_route = r
                    break

            attempt += 1
            visited_routes.add(primary_route.route_id())
            fallback_triggered = attempt > 1

            # Optional p95-delayed Hedged Request (only on attempt 1, pure read-only inference, >=2 routes)
            can_hedge = (
                req.allow_hedging
                and not req.tools
                and attempt == 1
                and len(ranked) >= 2
                and self.retry_budget.current_retry_ratio < 0.08
            )

            try:
                if can_hedge:
                    secondary_route = ranked[1]
                    resp, hedged_won = await HedgedExecutor.run(
                        primary_fn=functools.partial(
                            self._invoke_route,
                            req,
                            tier_cfg,
                            primary_route,
                            attempt,
                            fallback_triggered,
                            deadline_at,
                        ),
                        secondary_fn=functools.partial(
                            self._invoke_route,
                            req,
                            tier_cfg,
                            secondary_route,
                            attempt + 1,
                            True,
                            deadline_at,
                        ),
                        p95_hedge_delay_sec=tier_cfg.p95_hedge_delay_ms / 1000.0,
                    )
                    if hedged_won:
                        visited_routes.add(secondary_route.route_id())
                        resp.hedged_winner = True
                else:
                    resp = await self._invoke_route(
                        req, tier_cfg, primary_route, attempt, fallback_triggered, deadline_at
                    )

                # STAGE 6: Reconcile actual vs estimated tokens & pin session for Prefix Caching
                await self.rate_limiter.reconcile_tenant_tpm(
                    req.tenant_id, estimated_total, resp.usage.total_tokens
                )
                winning_route = next(
                    (r for r in ranked if r.provider == resp.provider and r.model == resp.model),
                    primary_route,
                )
                self.scorer.pin_session(req.thread_id, winning_route)
                return resp

            except NormalizedLLMError as err:
                last_error = err

                # Non-retryable application bugs abort immediately and NEVER trip CB or fail over!
                if not err.should_failover:
                    raise

                # Context overflow -> dynamically pivot to larger-context tier if configured
                if (
                    err.error_class == ErrorClass.CONTEXT_OVERFLOW
                    and tier_cfg.context_overflow_target
                    and tier_cfg.context_overflow_target in self.config.tiers
                ):
                    active_tier = tier_cfg.context_overflow_target
                    tier_cfg = self.config.tiers[active_tier]
                    candidate_pool = list(tier_cfg.routes)
                    continue

                # Respect 10% Retry Budget before spending a fallback/retry hop
                if not self.retry_budget.can_retry():
                    break

                # Short Retry-After (<2s) uses Full Jitter; otherwise fail over immediately
                if err.retry_after_sec is not None and 0 < err.retry_after_sec < 2.0:
                    await asyncio.sleep(full_jitter_delay(attempt, base_sec=0.1, max_sec=err.retry_after_sec))

        # All compliant routes exhausted or circuits OPEN -> Level 1/2/3 Graceful Degradation
        if last_error and last_error.error_class == ErrorClass.NON_RETRYABLE_APP:
            raise last_error
        return await self.degradation_handler.handle_all_providers_down(req)

    async def _invoke_route(
        self,
        req: CanonicalRequest,
        tier_cfg: TierConfig,
        route: RouteConfig,
        attempt: int,
        fallback_triggered: bool,
        deadline_at: float,
    ) -> CanonicalResponse:
        adapter = self.adapters[route.provider]

        # STAGE 3B: Prompt Adapter Matrix + Canonical Pydantic Schema Compiler
        messages = (
            PromptAdapterRegistry.render_messages(req.semantic_prompt, route.family)
            if req.semantic_prompt is not None
            else list(req.messages)
        )
        compiled_schema = (
            SchemaCompiler.compile(req.response_schema, route.family)
            if req.response_schema is not None
            else None
        )

        # STAGE 6 (Start OTel GenAI Span wrapping Stages 4 & 5)
        with self.telemetry.start_attempt_span(
            provider=route.provider,
            request_model=route.model,
            tenant_id=req.tenant_id,
            workflow_id=req.workflow_id,
            capability_tier=req.capability_tier,
            attempt_number=attempt,
            fallback_triggered=fallback_triggered,
        ) as span:
            remaining = max(0.05, deadline_at - time.monotonic())
            ttft_sec = min(tier_cfg.timeouts.ttft_ms / 1000.0, remaining)
            connect_sec = min(tier_cfg.timeouts.connect_ms / 1000.0, remaining)
            inter_chunk_sec = min(tier_cfg.timeouts.inter_chunk_ms / 1000.0, remaining)

            # STAGE 4: Per-Provider Bulkhead + Layered Timeouts
            resp = await self._call_adapter_with_resilience(
                adapter=adapter,
                route=route,
                messages=messages,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                compiled_schema=compiled_schema,
                tools=req.tools or None,
                connect_sec=connect_sec,
                ttft_sec=ttft_sec,
                inter_chunk_sec=inter_chunk_sec,
                deadline_at=deadline_at,
                span=span,
            )

            # STAGE 5A: Silent Degradation Guard (<1ms HTTP 200 OK sanity check)
            degradation_reason = SilentDegradationGuard.check(
                resp.text,
                resp.finish_reason,
                has_tool_intents=bool(resp.tool_intents),
            )
            if degradation_reason is not None:
                await self.circuit_breakers.record_outcome(route.provider, route.model, is_failure=True)
                norm = NormalizedLLMError(
                    provider=route.provider,
                    model=route.model,
                    error_class=ErrorClass.SILENT_DEGRADATION,
                    http_status=200,
                    vendor_code=degradation_reason,
                    message=f"Silent model degradation detected: {degradation_reason}",
                )
                span.set_attribute("gateway.error_class", norm.error_class.value)
                raise norm

            # STAGE 5B: Local Pydantic Schema Validation + 1x Self-Repair Loop
            if req.response_schema is not None:
                try:
                    resp.parsed_output = SchemaCompiler.validate_and_parse(req.response_schema, resp.text)
                except Exception as val_exc:
                    repair_msg = CanonicalMessage.text(
                        "user", SchemaCompiler.build_repair_instruction(resp.text, val_exc)
                    )
                    repaired = await self._call_adapter_with_resilience(
                        adapter=adapter,
                        route=route,
                        messages=[
                            *messages,
                            CanonicalMessage.text("assistant", resp.text),
                            repair_msg,
                        ],
                        max_tokens=req.max_tokens,
                        temperature=0.0,
                        compiled_schema=compiled_schema,
                        tools=None,
                        connect_sec=connect_sec,
                        ttft_sec=ttft_sec,
                        inter_chunk_sec=inter_chunk_sec,
                        deadline_at=deadline_at,
                        span=span,
                    )
                    try:
                        repaired.parsed_output = SchemaCompiler.validate_and_parse(
                            req.response_schema, repaired.text
                        )
                        resp = repaired
                    except Exception as second_exc:
                        norm = NormalizedLLMError(
                            provider=route.provider,
                            model=route.model,
                            error_class=ErrorClass.SCHEMA_VALIDATION,
                            http_status=200,
                            vendor_code="SCHEMA_VALIDATION_FAILED",
                            message=f"Schema validation failed after 1x local repair: {second_exc}",
                        )
                        span.set_attribute("gateway.error_class", norm.error_class.value)
                        raise norm from second_exc

            # STAGE 6: Update EWMA, CB, Cost & OTel GenAI Span Attributes
            is_slow_call = resp.ttft_ms > tier_cfg.timeouts.ttft_ms
            await self.circuit_breakers.record_outcome(
                route.provider, route.model, is_failure=False, is_slow=is_slow_call
            )
            await self.scorer.update_ewma_ttft(route.provider, route.model, resp.ttft_ms)

            cost_usd = route.estimate_cost_usd(resp.usage.input_tokens, resp.usage.output_tokens)
            resp.cost_usd = round(cost_usd, 6)
            resp.attempt_number = attempt
            resp.fallback_triggered = fallback_triggered

            span.set_attribute("gen_ai.response.model", resp.model)
            span.set_attribute("gen_ai.usage.input_tokens", resp.usage.input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", resp.usage.output_tokens)
            span.set_attribute("gen_ai.usage.cached_tokens", resp.usage.cached_tokens)
            span.set_attribute("gateway.llm.cost_usd", resp.cost_usd)
            span.set_attribute("gateway.llm.ttft_ms", round(resp.ttft_ms, 2))
            return resp

    async def _call_adapter_with_resilience(
        self,
        *,
        adapter: LLMProviderAdapter,
        route: RouteConfig,
        messages: list[CanonicalMessage],
        max_tokens: int,
        temperature: float,
        compiled_schema: dict[str, Any] | None,
        tools: list[dict[str, Any]] | None,
        connect_sec: float,
        ttft_sec: float,
        inter_chunk_sec: float,
        deadline_at: float,
        span: Any,
    ) -> CanonicalResponse:
        """Invoke a provider adapter guarded by bulkhead, deadline, and error normalization."""
        remaining = max(0.05, deadline_at - time.monotonic())
        try:
            async with self.bulkheads.acquire(route.provider):
                return await asyncio.wait_for(
                    adapter.complete(
                        model=route.model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        compiled_schema=compiled_schema,
                        tools=tools,
                        connect_timeout_sec=connect_sec,
                        ttft_timeout_sec=ttft_sec,
                        inter_chunk_timeout_sec=inter_chunk_sec,
                    ),
                    timeout=remaining,
                )
        except BulkheadFullError as exc:
            norm = NormalizedLLMError(
                provider=route.provider,
                model=route.model,
                error_class=ErrorClass.TRANSIENT_PROVIDER,
                http_status=503,
                vendor_code="BULKHEAD_FULL",
                message=str(exc),
            )
            await self.circuit_breakers.record_outcome(route.provider, route.model, is_failure=True)
            span.set_attribute("gateway.error_class", norm.error_class.value)
            raise norm from exc
        except Exception as exc:
            norm = ProviderErrorNormalizer.normalize(route.provider, route.model, exc)
            if norm.impacts_circuit_breaker:
                is_slow = isinstance(exc, (asyncio.TimeoutError, TimeoutError))
                await self.circuit_breakers.record_outcome(
                    route.provider, route.model, is_failure=not is_slow, is_slow=is_slow
                )
            span.set_attribute("gateway.error_class", norm.error_class.value)
            raise norm from exc
