"""Stage 1 Hard Compliance, Capability, Circuit-Breaker & FinOps Cost Filter (Day 31 & 33)."""
from __future__ import annotations

from llm_gateway.config.schema import RouteConfig, TierConfig
from llm_gateway.domain.ast import CanonicalRequest
from llm_gateway.resilience.circuit_breaker import CircuitBreakerStore


class CompliancePolicyFilter:
    """Removes non-compliant, unhealthy, or over-budget routes BEFORE utility scoring runs."""

    def __init__(self, cb_store: CircuitBreakerStore) -> None:
        self._cb = cb_store

    async def filter_candidates(
        self,
        req: CanonicalRequest,
        tier_cfg: TierConfig,
        routes: list[RouteConfig],
        visited_routes: set[tuple[str, str]],
        estimated_input_tokens: int,
        active_tier: str | None = None,
    ) -> list[RouteConfig]:
        policy = req.compliance
        expected_tier = active_tier or req.capability_tier
        eligible: list[RouteConfig] = []

        for route in routes:
            # 1. Acyclic visited_routes check (Day 32)
            if route.route_id() in visited_routes:
                continue

            # 2. Hard Tenant Data Residency & Compliance Predicates (Day 31)
            if policy.allowed_regions and not any(
                r in policy.allowed_regions for r in route.regions
            ):
                continue
            if policy.requires_baa and not route.baa:
                continue
            if policy.requires_zdr and not route.zdr:
                continue
            if policy.allowed_providers is not None and route.provider not in policy.allowed_providers:
                continue
            if route.provider in policy.blocked_providers:
                continue

            # 3. Required Capabilities (e.g., json_schema, tools, vision)
            if any(cap not in route.capabilities for cap in req.required_capabilities):
                continue

            # 4. Tier-Locked FinOps Spillover Guard (Day 33)
            if (
                route.tier != expected_tier
                and (not tier_cfg.allow_up_tier or req.workload_class == "batch")
            ):
                continue

            # 5. Per-Execution Cost Ceiling Guard (Day 33)
            if req.max_cost_usd is not None:
                est_cost = route.estimate_cost_usd(estimated_input_tokens, req.max_tokens)
                if est_cost > req.max_cost_usd:
                    continue

            # 6. Circuit Breaker Check (Day 30)
            if not await self._cb.allow_request(route.provider, route.model):
                continue

            eligible.append(route)

        return eligible
