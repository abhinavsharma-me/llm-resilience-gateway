"""Production Hardening, Server, Config & Architecture Enforcement Tests."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import BaseModel, ValidationError

from llm_gateway import (
    CanonicalMessage,
    CanonicalRequest,
    GatewayConfig,
    LLMResilienceGateway,
    MockProviderAdapter,
    TenantCompliancePolicy,
)
from llm_gateway.config.schema import CircuitBreakerConfig, TimeoutConfig, UtilityWeights
from llm_gateway.resilience.circuit_breaker import CBState, CircuitBreakerStore
from llm_gateway.routing.hedged import HedgedExecutor
from llm_gateway.routing.scorer import MultiObjectiveScorer
from llm_gateway.server.app import create_app
from llm_gateway.store.memory_store import InMemoryStateStore


class SchemaA(BaseModel):
    answer: str


class SchemaB(BaseModel):
    score: int


def _base_config_dict() -> dict:
    return {
        "circuit_breaker": {
            "window_sec": 30.0,
            "min_calls": 3,
            "fail_rate_threshold": 0.20,
            "slow_call_rate_threshold": 0.50,
            "open_cooldown_sec": 30.0,
            "half_open_probes_required": 2,
        },
        "tiers": {
            "tier1_reasoning": {
                "max_fallback_hops": 3,
                "p95_hedge_delay_ms": 100,
                "timeouts": {"connect_ms": 500, "ttft_ms": 500, "inter_chunk_ms": 500, "total_ms": 5000},
                "routes": [
                    {
                        "provider": "openai",
                        "model": "gpt-4o",
                        "family": "openai",
                        "regions": ["us"],
                        "baa": False,
                        "cost_in": 2.5,
                        "cost_out": 10.0,
                        "quality_score": 0.95,
                    },
                    {
                        "provider": "bedrock",
                        "model": "claude-3-7-sonnet",
                        "family": "anthropic",
                        "regions": ["us", "eu"],
                        "baa": True,
                        "cost_in": 3.0,
                        "cost_out": 15.0,
                        "quality_score": 0.94,
                    },
                ],
            }
        },
    }


class TestResilienceFixes(unittest.IsolatedAsyncioTestCase):
    async def test_hedged_executor_does_not_cancel_primary_when_secondary_fails_fast(self) -> None:
        async def slow_healthy_primary() -> str:
            await asyncio.sleep(0.08)
            return "primary-ok"

        async def fast_failing_secondary() -> str:
            await asyncio.sleep(0.005)
            raise RuntimeError("secondary 503")

        res, secondary_won = await HedgedExecutor.run(
            primary_fn=slow_healthy_primary,
            secondary_fn=fast_failing_secondary,
            p95_hedge_delay_sec=0.02,
        )
        self.assertEqual(res, "primary-ok")
        self.assertFalse(secondary_won)

    async def test_repair_call_error_is_normalized_and_fails_over(self) -> None:
        gw = LLMResilienceGateway(GatewayConfig.from_dict(_base_config_dict()))
        calls = {"openai": 0}

        def openai_first_bad_json_then_503(msgs: list[CanonicalMessage], model: str) -> str:
            calls["openai"] += 1
            if calls["openai"] == 1:
                return "not-valid-json"
            err = RuntimeError("upstream unavailable")
            err.status_code = 503  # type: ignore[attr-defined]
            raise err

        gw.register_adapter(
            MockProviderAdapter("openai", "openai", scripted_fn=openai_first_bad_json_then_503)
        )
        gw.register_adapter(
            MockProviderAdapter("bedrock", "anthropic", response_text='{"answer": "recovered"}')
        )

        resp = await gw.complete(
            CanonicalRequest(
                tenant_id="t-repair",
                response_schema=SchemaA,
                messages=[CanonicalMessage.text("user", "Reply in JSON")],
            )
        )
        self.assertEqual(resp.provider, "bedrock")
        self.assertIsInstance(resp.parsed_output, SchemaA)
        self.assertEqual(resp.parsed_output.answer, "recovered")

    async def test_singleflight_isolates_different_schemas_and_compliance(self) -> None:
        gw = LLMResilienceGateway(GatewayConfig.from_dict(_base_config_dict()))
        gw.register_adapter(
            MockProviderAdapter("openai", "openai", response_text='{"answer": "ok"}', latency_ms=20.0)
        )
        gw.register_adapter(
            MockProviderAdapter("bedrock", "anthropic", response_text='{"score": 42}', latency_ms=20.0)
        )

        req_a = CanonicalRequest(
            tenant_id="t-sf",
            response_schema=SchemaA,
            compliance=TenantCompliancePolicy(allowed_providers=["openai"]),
            messages=[CanonicalMessage.text("user", "Same prompt")],
        )
        req_b = CanonicalRequest(
            tenant_id="t-sf",
            response_schema=SchemaB,
            compliance=TenantCompliancePolicy(allowed_providers=["bedrock"]),
            messages=[CanonicalMessage.text("user", "Same prompt")],
        )
        self.assertNotEqual(req_a.prompt_fingerprint(), req_b.prompt_fingerprint())
        resp_a, resp_b = await asyncio.gather(gw.complete(req_a), gw.complete(req_b))
        self.assertIsInstance(resp_a.parsed_output, SchemaA)
        self.assertIsInstance(resp_b.parsed_output, SchemaB)

    async def test_distributed_circuit_breaker_respects_open_cooldown_across_instances(self) -> None:
        store = InMemoryStateStore()
        cfg = CircuitBreakerConfig(min_calls=2, open_cooldown_sec=30.0)
        cb_pod_a = CircuitBreakerStore(store, cfg)
        cb_pod_b = CircuitBreakerStore(store, cfg)

        await cb_pod_a.force_open("openai", "gpt-4o")
        self.assertEqual(await cb_pod_b.get_state("openai", "gpt-4o"), CBState.OPEN)
        # Pod B has no local _opened_at; it must still enforce the distributed cooldown!
        allowed = await cb_pod_b.allow_request("openai", "gpt-4o")
        self.assertFalse(allowed)

    async def test_scorer_session_affinity_is_bounded_lru(self) -> None:
        store = InMemoryStateStore()
        scorer = MultiObjectiveScorer(store, max_session_entries=2)
        cfg = GatewayConfig.from_dict(_base_config_dict())
        routes = cfg.tiers["tier1_reasoning"].routes

        scorer.pin_session("thread-1", routes[0])
        scorer.pin_session("thread-2", routes[0])
        scorer.pin_session("thread-3", routes[1])

        self.assertNotIn("thread-1", scorer._session_affinity)
        self.assertEqual(len(scorer._session_affinity), 2)


class TestStrictConfigValidation(unittest.TestCase):
    def test_rejects_cyclic_overflow_targets(self) -> None:
        data = {
            "tiers": {
                "tier_a": {"context_overflow_target": "tier_b", "routes": []},
                "tier_b": {"context_overflow_target": "tier_a", "routes": []},
            }
        }
        with self.assertRaises(ValidationError):
            GatewayConfig.from_dict(data)

    def test_rejects_missing_overflow_target(self) -> None:
        data = {"tiers": {"tier_a": {"context_overflow_target": "does_not_exist", "routes": []}}}
        with self.assertRaises(ValidationError):
            GatewayConfig.from_dict(data)

    def test_rejects_invalid_timeout_hierarchy(self) -> None:
        with self.assertRaises(ValidationError):
            TimeoutConfig(connect_ms=1000, ttft_ms=6000, inter_chunk_ms=1000, total_ms=5000)

    def test_rejects_zero_utility_weights(self) -> None:
        with self.assertRaises(ValidationError):
            UtilityWeights(w_quality=0.0, w_cost=0.0, w_latency=0.0)

    def test_rejects_duplicate_routes_in_tier(self) -> None:
        data = _base_config_dict()
        data["tiers"]["tier1_reasoning"]["routes"].append(dict(data["tiers"]["tier1_reasoning"]["routes"][0]))
        with self.assertRaises(ValidationError):
            GatewayConfig.from_dict(data)


class TestStandaloneServer(unittest.TestCase):
    def test_factory_boots_without_args_and_serves_probes(self) -> None:
        from fastapi.testclient import TestClient

        with patch.dict(os.environ, {"LLM_GATEWAY_ENABLE_MOCK": "1"}, clear=False):
            app = create_app()
        client = TestClient(app)

        health = client.get("/v1/health")
        self.assertEqual(health.status_code, 200)
        self.assertIn("X-Request-Id", health.headers)
        self.assertIn("X-Gateway-Latency-Ms", health.headers)

        ready = client.get("/v1/ready")
        self.assertEqual(ready.status_code, 200)
        self.assertEqual(ready.json()["status"], "ready")

    def test_bearer_auth_and_openai_compatible_chat_endpoint(self) -> None:
        from fastapi.testclient import TestClient

        gw = LLMResilienceGateway(GatewayConfig.from_dict(_base_config_dict()))
        gw.register_adapter(MockProviderAdapter("openai", "openai", response_text="Server OK"))

        with patch.dict(os.environ, {"LLM_GATEWAY_API_KEYS": "secret-token-123"}, clear=False):
            app = create_app(gw)

        client = TestClient(app)

        # Unauthenticated health probe stays open; inference endpoints require Bearer token
        self.assertEqual(client.get("/v1/health").status_code, 200)
        self.assertEqual(
            client.post(
                "/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}
            ).status_code,
            401,
        )

        ok = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret-token-123", "X-Tenant-Id": "acme"},
            json={"model": "tier1_reasoning", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(ok.status_code, 200)
        body = ok.json()
        self.assertEqual(body["choices"][0]["message"]["content"], "Server OK")
        self.assertEqual(body["gateway_metadata"]["provider"], "openai")

        bad_json = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret-token-123", "Content-Type": "application/json"},
            content="{invalid-json",
        )
        self.assertEqual(bad_json.status_code, 400)

    def test_ready_503_when_no_adapters_and_complete_and_circuits_endpoints(self) -> None:
        from fastapi.testclient import TestClient

        gw_empty = LLMResilienceGateway(GatewayConfig.from_dict(_base_config_dict()))
        empty_client = TestClient(create_app(gw_empty))
        self.assertEqual(empty_client.get("/v1/ready").status_code, 503)

        gw = LLMResilienceGateway(GatewayConfig.from_dict(_base_config_dict()))
        gw.register_adapter(MockProviderAdapter("openai", "openai", response_text="Canonical OK"))
        client = TestClient(create_app(gw))

        circuits = client.get("/v1/circuits")
        self.assertEqual(circuits.status_code, 200)
        self.assertEqual(circuits.json()["openai:gpt-4o"], "CLOSED")

        complete_resp = client.post(
            "/v1/complete",
            json={
                "tenant_id": "t-http",
                "capability_tier": "tier1_reasoning",
                "messages": [{"role": "user", "blocks": [{"type": "text", "text": "hello"}]}],
            },
        )
        self.assertEqual(complete_resp.status_code, 200)
        self.assertEqual(complete_resp.json()["text"], "Canonical OK")

    def test_chaos_proxy_fault_injection(self) -> None:
        from fastapi.testclient import TestClient

        from llm_gateway.testing.chaos_proxy import create_chaos_proxy_app

        client = TestClient(create_chaos_proxy_app())
        self.assertEqual(client.post("/openai/v1/chat/completions").status_code, 200)

        client.post("/admin/fault/openai/429")
        r429 = client.post("/openai/v1/chat/completions")
        self.assertEqual(r429.status_code, 429)
        self.assertEqual(r429.headers.get("Retry-After"), "15")

        client.post("/admin/fault/openai/503")
        self.assertEqual(client.post("/openai/v1/chat/completions").status_code, 503)

        client.post("/admin/fault/openai/corrupt_json")
        self.assertIn("broken_json", client.post("/openai/v1/chat/completions").text)


class TestAdaptersAndRedisFailOpen(unittest.IsolatedAsyncioTestCase):
    def test_openai_and_anthropic_message_translation(self) -> None:
        from llm_gateway.adapters import AnthropicAdapter, OpenAIAdapter
        from llm_gateway.domain.ast import ThinkingBlock, ToolResultBlock, ToolUseBlock

        msgs = [
            CanonicalMessage.text("system", "Be concise."),
            CanonicalMessage.text("user", "Check status."),
            CanonicalMessage(
                role="assistant",
                blocks=[
                    ThinkingBlock(text="internal chain", signature="sig-1"),
                    ToolUseBlock(call_id="c1", name="get_status", arguments={"id": 1}),
                ],
            ),
            CanonicalMessage(
                role="tool",
                blocks=[ToolResultBlock(call_id="c1", content="OK")],
            ),
        ]
        oa_msgs = OpenAIAdapter.translate_messages(msgs)
        self.assertEqual(oa_msgs[0]["role"], "system")
        self.assertEqual(oa_msgs[2]["tool_calls"][0]["function"]["name"], "get_status")
        # ThinkingBlock must be stripped for OpenAI
        self.assertNotIn("internal chain", str(oa_msgs))

        sys_prompt, ant_msgs = AnthropicAdapter.translate_messages(msgs)
        self.assertEqual(sys_prompt, "Be concise.")
        self.assertEqual(ant_msgs[0]["role"], "user")

    async def test_redis_state_store_fails_open_to_memory(self) -> None:
        from llm_gateway.store.redis_store import ResilientRedisStateStore

        class BrokenRedis:
            async def get(self, key: str) -> None:
                raise ConnectionError("redis down")

            async def set(self, *args: object, **kwargs: object) -> None:
                raise ConnectionError("redis down")

            async def delete(self, key: str) -> None:
                raise ConnectionError("redis down")

            def pipeline(self) -> object:
                raise ConnectionError("redis down")

            async def eval(self, *args: object, **kwargs: object) -> None:
                raise ConnectionError("redis down")

        store = ResilientRedisStateStore(BrokenRedis())
        await store.set("k1", "v1", ttl_sec=30)
        self.assertEqual(await store.get("k1"), "v1")
        self.assertFalse(await store.set_nx("k1", "v2", ttl_sec=30))
        allowed, _, _ = await store.token_bucket_consume("tb", 100.0, 10.0, 20.0, ttl_sec=30)
        self.assertTrue(allowed)
        members = await store.zadd_and_count("z1", "OK:1", 100.0, 30.0, ttl_sec=30)
        self.assertEqual(members, ["OK:1"])


class TestArchitectureAndScriptsEnforcement(unittest.TestCase):
    def test_hexagonal_boundaries_and_diagrams_pass(self) -> None:
        root = Path(__file__).resolve().parent.parent
        spec = importlib.util.spec_from_file_location(
            "validate_architecture", root / "scripts" / "validate_architecture.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        self.assertEqual(mod.check_hexagonal_boundaries(), [])
        self.assertEqual(mod.check_architecture_diagrams(), [])

    def test_repo_strict_validation_passes(self) -> None:
        root = Path(__file__).resolve().parent.parent
        spec = importlib.util.spec_from_file_location("validate_repo", root / "scripts" / "validate_repo.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        self.assertEqual(mod.validate_python_files(), [])
        self.assertEqual(mod.validate_shell_scripts(), [])
        self.assertEqual(mod.validate_configs_and_workflows(), [])


if __name__ == "__main__":
    unittest.main()
