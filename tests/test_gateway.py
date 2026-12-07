"""Comprehensive Test Suite verifying every Day 37 LLD & Module 4 Resilience Pillar."""

from __future__ import annotations

import asyncio
import unittest
from typing import Literal

from pydantic import BaseModel, Field

from llm_gateway import (
    CanonicalMessage,
    CanonicalRequest,
    ErrorClass,
    GatewayConfig,
    GracefulDegradationHandler,
    LLMResilienceGateway,
    MockProviderAdapter,
    NormalizedLLMError,
    RedisKeys,
    RedisTTLs,
    SemanticPrompt,
    TenantCompliancePolicy,
)
from llm_gateway.observability import GatewayTelemetry
from llm_gateway.resilience.circuit_breaker import CBState


class RiskOutput(BaseModel):
    reasoning: str = Field(description="Reasoning before verdict")
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]


def make_base_config(cb_min_calls: int = 5) -> GatewayConfig:
    return GatewayConfig.from_dict(
        {
            "circuit_breaker": {
                "window_sec": 30.0,
                "min_calls": cb_min_calls,
                "fail_rate_threshold": 0.20,
                "slow_call_rate_threshold": 0.50,
                "open_cooldown_sec": 30.0,
                "half_open_probes_required": 2,
            },
            "tiers": {
                "tier1_reasoning": {
                    "allow_up_tier": False,
                    "max_fallback_hops": 3,
                    "p95_hedge_delay_ms": 100,
                    "context_overflow_target": "tier3_long_context",
                    "timeouts": {
                        "connect_ms": 500,
                        "ttft_ms": 500,
                        "inter_chunk_ms": 500,
                        "total_ms": 5000,
                    },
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
                            "context_limit": 128000,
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
                            "context_limit": 200000,
                        },
                        {
                            "provider": "gemini",
                            "model": "gemini-2.5-pro",
                            "family": "gemini",
                            "regions": ["us", "eu"],
                            "baa": True,
                            "cost_in": 1.25,
                            "cost_out": 10.0,
                            "quality_score": 0.92,
                            "context_limit": 1000000,
                        },
                    ],
                },
                "tier3_long_context": {
                    "allow_up_tier": False,
                    "max_fallback_hops": 2,
                    "routes": [
                        {
                            "provider": "gemini",
                            "model": "gemini-2.5-pro",
                            "family": "gemini",
                            "regions": ["us", "eu"],
                            "baa": True,
                            "cost_in": 1.25,
                            "cost_out": 10.0,
                            "quality_score": 0.92,
                            "context_limit": 1000000,
                        }
                    ],
                },
            },
        }
    )


class TestLLMResilienceGateway(unittest.IsolatedAsyncioTestCase):
    async def test_01_transient_503_failover_and_otel_spans(self):
        telemetry = GatewayTelemetry(record_local=True)
        gw = LLMResilienceGateway(make_base_config(), telemetry=telemetry)
        gw.register_adapter(MockProviderAdapter("openai", "openai", fault_mode="503"))
        gw.register_adapter(MockProviderAdapter("bedrock", "anthropic", response_text="Bedrock OK"))
        gw.register_adapter(MockProviderAdapter("gemini", "gemini", response_text="Gemini OK"))

        resp = await gw.complete(
            CanonicalRequest(
                tenant_id="t-1",
                workflow_id="wf-99",
                messages=[CanonicalMessage.text("user", "Hello")],
            )
        )
        self.assertIn(resp.provider, {"bedrock", "gemini"})
        self.assertTrue(resp.fallback_triggered or resp.provider == "gemini")
        # Verify OTel GenAI Semantic Convention attributes on recorded spans
        self.assertGreaterEqual(len(telemetry.recorded_spans), 1)
        last_span = telemetry.recorded_spans[-1]
        self.assertIn("gen_ai.system", last_span.attributes)
        self.assertEqual(last_span.attributes["gateway.tenant_id"], "t-1")
        self.assertEqual(last_span.attributes["gateway.workflow_id"], "wf-99")
        self.assertIn("gen_ai.usage.input_tokens", last_span.attributes)

    async def test_02_non_retryable_400_aborts_immediately_without_cb_impact(self):
        gw = LLMResilienceGateway(make_base_config(cb_min_calls=2))
        # Restrict to openai first so it hits 400_app directly
        openai_mock = MockProviderAdapter("openai", "openai", fault_mode="400_app")
        bedrock_mock = MockProviderAdapter("bedrock", "anthropic", response_text="Should not be called")
        gw.register_adapter(openai_mock)
        gw.register_adapter(bedrock_mock)

        with self.assertRaises(NormalizedLLMError) as ctx:
            await gw.complete(
                CanonicalRequest(
                    tenant_id="t-1",
                    compliance=TenantCompliancePolicy(allowed_providers=["openai", "bedrock"]),
                    messages=[CanonicalMessage.text("user", "Bad request")],
                )
            )
        self.assertEqual(ctx.exception.error_class, ErrorClass.NON_RETRYABLE_APP)
        self.assertEqual(bedrock_mock.call_count, 0)
        cb_state = await gw.circuit_breakers.get_state("openai", "gpt-4o")
        self.assertEqual(cb_state, CBState.CLOSED)

    async def test_03_circuit_breaker_trips_open_and_short_circuits(self):
        gw = LLMResilienceGateway(make_base_config(cb_min_calls=3))
        openai_mock = MockProviderAdapter("openai", "openai", fault_mode="503", latency_ms=1.0)
        bedrock_mock = MockProviderAdapter(
            "bedrock", "anthropic", response_text="Bedrock healthy", latency_ms=25.0
        )
        gw.register_adapter(openai_mock)
        gw.register_adapter(bedrock_mock)

        await gw.scorer.update_ewma_ttft("bedrock", "claude-3-7-sonnet", 2500.0)
        # Send 5 requests; after 3 failures OpenAI CB trips OPEN and stops receiving calls
        for i in range(5):
            resp = await gw.complete(
                CanonicalRequest(
                    tenant_id="t-cb",
                    allow_singleflight=False,
                    messages=[CanonicalMessage.text("user", f"Query {i}")],
                )
            )
            self.assertEqual(resp.provider, "bedrock")

        state = await gw.circuit_breakers.get_state("openai", "gpt-4o")
        self.assertEqual(state, CBState.OPEN)
        # OpenAI should have stopped receiving traffic after tripping at 3 calls
        self.assertEqual(openai_mock.call_count, 3)

    async def test_04_hard_compliance_filter_overrides_cost_and_latency(self):
        gw = LLMResilienceGateway(make_base_config())
        openai_mock = MockProviderAdapter("openai", "openai", response_text="US only", latency_ms=1.0)
        bedrock_mock = MockProviderAdapter(
            "bedrock", "anthropic", response_text="EU BAA compliant", latency_ms=5.0
        )
        gw.register_adapter(openai_mock)
        gw.register_adapter(bedrock_mock)

        resp = await gw.complete(
            CanonicalRequest(
                tenant_id="german-bank",
                compliance=TenantCompliancePolicy(allowed_regions=["eu"], requires_baa=True),
                messages=[CanonicalMessage.text("user", "Analyze EU contract")],
            )
        )
        self.assertEqual(resp.provider, "bedrock")
        self.assertEqual(openai_mock.call_count, 0)

    async def test_05_silent_degradation_guard_catches_http_200_repetition(self):
        gw = LLMResilienceGateway(make_base_config())
        gw.register_adapter(MockProviderAdapter("openai", "openai", fault_mode="repetition"))
        gw.register_adapter(
            MockProviderAdapter("bedrock", "anthropic", response_text="Clean verified output")
        )

        resp = await gw.complete(
            CanonicalRequest(
                tenant_id="t-1",
                messages=[CanonicalMessage.text("user", "Summarize clause 4")],
            )
        )
        self.assertEqual(resp.provider, "bedrock")
        self.assertEqual(resp.text, "Clean verified output")
        self.assertTrue(resp.fallback_triggered)

    async def test_06_schema_compiler_and_1x_local_repair(self):
        gw = LLMResilienceGateway(make_base_config())
        calls = {"n": 0}

        def scripted_repair(msgs, model):
            calls["n"] += 1
            if calls["n"] == 1:
                return '{"risk_level": "HIGH", broken_json'  # Corrupt on first try
            return '{"reasoning": "Repaired valid analysis.", "risk_level": "HIGH"}'

        gw.register_adapter(MockProviderAdapter("openai", "openai", scripted_fn=scripted_repair))

        resp = await gw.complete(
            CanonicalRequest(
                tenant_id="t-1",
                response_schema=RiskOutput,
                messages=[CanonicalMessage.text("user", "Assess risk")],
            )
        )
        self.assertEqual(calls["n"], 2)  # 1 initial + 1 local repair
        self.assertIsInstance(resp.parsed_output, RiskOutput)
        self.assertEqual(resp.parsed_output.risk_level, "HIGH")

    async def test_07_context_overflow_routes_to_long_context_tier(self):
        gw = LLMResilienceGateway(make_base_config())
        gw.register_adapter(MockProviderAdapter("openai", "openai", fault_mode="context_overflow"))
        gw.register_adapter(MockProviderAdapter("gemini", "gemini", response_text="1M context handled"))

        resp = await gw.complete(
            CanonicalRequest(
                tenant_id="t-1",
                messages=[CanonicalMessage.text("user", "Very long prompt")],
            )
        )
        self.assertEqual(resp.provider, "gemini")
        self.assertEqual(resp.text, "1M context handled")

    async def test_08_singleflight_coalesces_concurrent_identical_requests(self):
        gw = LLMResilienceGateway(make_base_config())
        openai_mock = MockProviderAdapter("openai", "openai", response_text="Shared summary", latency_ms=40.0)
        gw.register_adapter(openai_mock)

        req = CanonicalRequest(
            tenant_id="t-acme",
            acl_group_hash="legal-team",
            messages=[CanonicalMessage.text("user", "Summarize annual report")],
        )
        results = await asyncio.gather(*[gw.complete(req) for _ in range(10)])
        self.assertEqual(openai_mock.call_count, 1)  # 10 concurrent calls -> 1 upstream call!
        self.assertEqual(sum(1 for r in results if r.coalesced), 9)

    async def test_09_hedged_request_cancels_slow_primary(self):
        gw = LLMResilienceGateway(make_base_config())
        gw.register_adapter(
            MockProviderAdapter("openai", "openai", response_text="Slow primary", latency_ms=400.0)
        )
        gw.register_adapter(
            MockProviderAdapter("bedrock", "anthropic", response_text="Fast hedge", latency_ms=10.0)
        )

        resp = await gw.complete(
            CanonicalRequest(
                tenant_id="t-1",
                allow_hedging=True,
                messages=[CanonicalMessage.text("user", "Fast interactive query")],
            )
        )
        self.assertEqual(resp.provider, "bedrock")
        self.assertTrue(resp.hedged_winner)

    async def test_10_prompt_adapter_renders_family_specific_syntax(self):
        gw = LLMResilienceGateway(make_base_config())
        bedrock_mock = MockProviderAdapter("bedrock", "anthropic", response_text="XML parsed OK")
        gw.register_adapter(bedrock_mock)

        await gw.complete(
            CanonicalRequest(
                tenant_id="t-1",
                compliance=TenantCompliancePolicy(allowed_providers=["bedrock"]),
                semantic_prompt=SemanticPrompt(
                    instructions="Extract clauses.",
                    context_docs=["Doc A text"],
                    query="Find indemnity.",
                ),
            )
        )
        rendered = " ".join(m.plain_text() for m in bedrock_mock.last_messages)
        self.assertIn("<instructions>", rendered)
        self.assertIn("<documents>", rendered)
        self.assertIn("<query>", rendered)

    async def test_11_all_providers_down_graceful_degradation(self):
        async def level1_fallback(req: CanonicalRequest) -> str:
            return "Deterministic BM25 fallback: Clause 4.2 matched."

        gw = LLMResilienceGateway(
            make_base_config(),
            degradation_handler=GracefulDegradationHandler(level1_hook=level1_fallback),
        )
        gw.register_adapter(MockProviderAdapter("openai", "openai", fault_mode="503"))
        gw.register_adapter(MockProviderAdapter("bedrock", "anthropic", fault_mode="503"))
        gw.register_adapter(MockProviderAdapter("gemini", "gemini", fault_mode="503"))

        resp = await gw.complete(
            CanonicalRequest(
                tenant_id="t-1",
                messages=[CanonicalMessage.text("user", "Find clause 4.2")],
            )
        )
        self.assertEqual(resp.degradation_level, 1)
        self.assertIn("Deterministic BM25 fallback", resp.text)

    def test_12_redis_keys_and_ttls_match_day37_lld(self):
        self.assertEqual(RedisKeys.tenant_tpm("t1"), "gw:rl:tpm:t1")
        self.assertEqual(RedisKeys.provider_quota("openai", "gpt-4o"), "gw:rl:prov:openai:gpt-4o")
        self.assertEqual(RedisKeys.cb_state("bedrock", "claude"), "gw:cb:state:bedrock:claude")
        self.assertEqual(RedisKeys.cb_window("bedrock", "claude"), "gw:cb:win:bedrock:claude")
        self.assertEqual(RedisKeys.ewma_ttft("gemini", "pro"), "gw:ewma:ttft:gemini:pro")
        self.assertEqual(RedisKeys.singleflight_lock("t1", "acl1", "h1"), "gw:sf:lock:t1:acl1:h1")
        self.assertEqual(RedisTTLs.TENANT_TPM, 180)
        self.assertEqual(RedisTTLs.CB_STATE, 300)
        self.assertEqual(RedisTTLs.CB_WINDOW, 60)
        self.assertEqual(RedisTTLs.EWMA_TTFT, 600)
        self.assertEqual(RedisTTLs.SINGLEFLIGHT_LOCK, 30)


if __name__ == "__main__":
    unittest.main()
