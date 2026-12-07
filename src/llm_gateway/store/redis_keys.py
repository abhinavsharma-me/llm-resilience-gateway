"""Complete Redis Key Namespace & Mandatory TTL Specification (Day 37 LLD §3.4).

Every Redis key in the gateway MUST use a gw:* prefix and an explicit bounded TTL
so Redis memory never leaks and never evicts critical circuit-breaker state.
"""

from __future__ import annotations


class RedisTTLs:
    TENANT_TPM: int = 180
    PROVIDER_QUOTA: int = 180
    CB_STATE: int = 300
    CB_WINDOW: int = 60
    EWMA_TTFT: int = 600
    SINGLEFLIGHT_LOCK: int = 30


class RedisKeys:
    @staticmethod
    def tenant_tpm(tenant_id: str) -> str:
        return f"gw:rl:tpm:{tenant_id}"

    @staticmethod
    def provider_quota(provider: str, model: str) -> str:
        return f"gw:rl:prov:{provider}:{model}"

    @staticmethod
    def cb_state(provider: str, model: str) -> str:
        return f"gw:cb:state:{provider}:{model}"

    @staticmethod
    def cb_window(provider: str, model: str) -> str:
        return f"gw:cb:win:{provider}:{model}"

    @staticmethod
    def ewma_ttft(provider: str, model: str) -> str:
        return f"gw:ewma:ttft:{provider}:{model}"

    @staticmethod
    def singleflight_lock(tenant_id: str, acl_group_hash: str, prompt_hash: str) -> str:
        return f"gw:sf:lock:{tenant_id}:{acl_group_hash}:{prompt_hash}"
