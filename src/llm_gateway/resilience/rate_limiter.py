"""Hierarchical Token-Bucket Rate Limiter (Tenant TPM + Predictive Provider Quota) (Day 10 & 37)."""
from __future__ import annotations

from llm_gateway.config.schema import RateLimitConfig, RouteConfig
from llm_gateway.ports.store import StateStorePort
from llm_gateway.store.redis_keys import RedisKeys, RedisTTLs


class RateLimitExceededError(Exception):
    def __init__(self, scope: str, retry_after_ms: int) -> None:
        super().__init__(f"Rate limit exceeded for {scope}; retry after {retry_after_ms}ms")
        self.scope = scope
        self.retry_after_ms = retry_after_ms


class RateLimiterStore:
    def __init__(self, store: StateStorePort, config: RateLimitConfig) -> None:
        self._store = store
        self._cfg = config

    async def check_tenant_tpm(self, tenant_id: str, estimated_tokens: int) -> tuple[bool, int]:
        allowed, _, retry_ms = await self._store.token_bucket_consume(
            key=RedisKeys.tenant_tpm(tenant_id),
            capacity=self._cfg.default_tenant_tpm_capacity,
            refill_per_sec=self._cfg.default_tenant_tpm_refill_per_sec,
            cost=float(estimated_tokens),
            ttl_sec=RedisTTLs.TENANT_TPM,
        )
        return allowed, retry_ms

    async def reconcile_tenant_tpm(
        self, tenant_id: str, estimated_tokens: int, actual_tokens: int
    ) -> None:
        delta = estimated_tokens - actual_tokens
        if delta > 0:
            await self._store.token_bucket_refund(
                key=RedisKeys.tenant_tpm(tenant_id),
                capacity=self._cfg.default_tenant_tpm_capacity,
                refund=float(delta),
                ttl_sec=RedisTTLs.TENANT_TPM,
            )

    async def check_provider_quota(self, route: RouteConfig, estimated_tokens: int) -> bool:
        allowed, _, _ = await self._store.token_bucket_consume(
            key=RedisKeys.provider_quota(route.provider, route.model),
            capacity=route.provider_tpm_capacity,
            refill_per_sec=route.provider_tpm_refill_per_sec,
            cost=float(estimated_tokens),
            ttl_sec=RedisTTLs.PROVIDER_QUOTA,
        )
        return allowed
