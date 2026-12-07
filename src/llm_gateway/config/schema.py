"""Declarative YAML / Pydantic v2 Configuration Schema (Day 37 LLD §3.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator


class TimeoutConfig(BaseModel):
    connect_ms: int = Field(default=2000, gt=0)
    ttft_ms: int = Field(default=5000, gt=0)
    inter_chunk_ms: int = Field(default=5000, gt=0)
    total_ms: int = Field(default=30000, gt=0)

    @model_validator(mode="after")
    def validate_timeout_hierarchy(self) -> TimeoutConfig:
        if self.connect_ms > self.total_ms:
            raise ValueError("connect_ms must be <= total_ms")
        if self.ttft_ms > self.total_ms:
            raise ValueError("ttft_ms must be <= total_ms")
        if self.inter_chunk_ms > self.total_ms:
            raise ValueError("inter_chunk_ms must be <= total_ms")
        return self


class UtilityWeights(BaseModel):
    w_quality: float = Field(default=0.45, ge=0.0)
    w_cost: float = Field(default=0.25, ge=0.0)
    w_latency: float = Field(default=0.30, ge=0.0)

    @model_validator(mode="after")
    def validate_non_zero_sum(self) -> UtilityWeights:
        if (self.w_quality + self.w_cost + self.w_latency) <= 0.0:
            raise ValueError("UtilityWeights must sum to > 0")
        return self


class RouteConfig(BaseModel):
    provider: str
    model: str
    family: str = "openai"  # "openai" | "anthropic" | "gemini" | "open_weight"
    regions: list[str] = Field(default_factory=lambda: ["us"])
    baa: bool = False
    zdr: bool = True
    cost_in: float = 1.0  # USD per 1M input tokens
    cost_out: float = 3.0  # USD per 1M output tokens
    quality_score: float = Field(default=0.90, ge=0.0, le=1.0)
    context_limit: int = 128_000
    capabilities: list[str] = Field(default_factory=lambda: ["json_schema", "tools"])
    provider_tpm_capacity: float = 2_000_000.0
    provider_tpm_refill_per_sec: float = 33_333.0
    bulkhead_concurrency: int = 100
    tier: str = "tier1_reasoning"

    def route_id(self) -> tuple[str, str]:
        return (self.provider, self.model)

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.cost_in + output_tokens * self.cost_out) / 1_000_000.0


class TierConfig(BaseModel):
    allow_up_tier: bool = False
    max_fallback_hops: int = Field(default=3, ge=1, le=5)
    p95_hedge_delay_ms: int = Field(default=2000, ge=100)
    timeouts: TimeoutConfig = Field(default_factory=TimeoutConfig)
    weights: UtilityWeights = Field(default_factory=UtilityWeights)
    context_overflow_target: str | None = None  # e.g., "tier3_long_context"
    routes: list[RouteConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_routes(self) -> TierConfig:
        seen: set[tuple[str, str]] = set()
        for route in self.routes:
            rid = route.route_id()
            if rid in seen:
                raise ValueError(f"Duplicate route '{rid[0]}:{rid[1]}' in tier")
            seen.add(rid)
        return self


class CircuitBreakerConfig(BaseModel):
    window_sec: float = 30.0
    min_calls: int = 20
    fail_rate_threshold: float = 0.20
    slow_call_rate_threshold: float = 0.50
    open_cooldown_sec: float = 30.0
    half_open_probes_required: int = 3


class RateLimitConfig(BaseModel):
    default_tenant_tpm_capacity: float = 500_000.0
    default_tenant_tpm_refill_per_sec: float = 8_333.0
    retry_budget_ratio: float = 0.10
    retry_budget_window_sec: float = 60.0
    retry_budget_min_per_min: int = 10


class GatewayConfig(BaseModel):
    service_name: str = "llm-resilience-gateway"
    redis_url: str | None = None
    ewma_alpha: float = Field(default=0.2, gt=0.0, le=1.0)
    sticky_session_bonus: float = 0.08  # Preserves Provider Prefix Caching across turns
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    tiers: dict[str, TierConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_overflow_dag(self) -> GatewayConfig:
        for tier_name, tier_cfg in self.tiers.items():
            target = tier_cfg.context_overflow_target
            if target is None:
                continue
            if target not in self.tiers:
                raise ValueError(
                    f"Tier '{tier_name}' context_overflow_target '{target}' does not exist in tiers"
                )
            # Detect cycles in context_overflow_target chain
            visited = {tier_name}
            cur: str | None = target
            while cur is not None:
                if cur in visited:
                    raise ValueError(f"Cyclic context_overflow_target chain detected involving '{cur}'")
                visited.add(cur)
                cur = self.tiers[cur].context_overflow_target
        return self

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GatewayConfig:
        # Propagate tier name onto child RouteConfig objects
        tiers = data.get("tiers", {})
        for tier_name, tier_val in tiers.items():
            for route in tier_val.get("routes", []):
                route.setdefault("tier", tier_name)
        return cls.model_validate(data)


def load_config_from_yaml(path: str | Path) -> GatewayConfig:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load YAML configs. Install with: pip install llm-resilience-gateway[yaml]"
        ) from exc
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return GatewayConfig.from_dict(raw or {})
