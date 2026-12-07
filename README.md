# llm-resilience-gateway

An open-source, embeddable **Multi-Provider LLM Resilience Gateway** engineered with Hexagonal Architecture (Ports & Adapters). Use it either **directly embedded inside your Python application** (zero extra network hops) or as a **standalone OpenAI-compatible HTTP gateway** for polyglot stacks.


I have built it in my day 37 of my Princpal Ai Architect journey. See my Full notes [here](https://github.com/abhinavsharma-me/ai-architect)

## Why This Gateway?
- **Hexagonal & Zero Lock-In:** Canonical Message AST (`CanonicalRequest`, `CanonicalMessage`, `CanonicalResponse`) isolates your business logic from OpenAI, AWS Bedrock, Anthropic, Gemini, and OpenRouter SDK churn.
- **6-Stage Production Pipeline:** Rate Limiting + Singleflight -> Compliance Filter + Circuit Breakers -> Multi-Objective Utility Scoring + Prompt Adapter + Schema Compiler -> Per-Provider Bulkheads + Layered Timeouts + p95 Hedging -> 5-Class Error Normalizer + Silent Degradation Guard + 1x Schema Repair -> OpenTelemetry GenAI Spans.
- **Dual-Mode Adoption:**
  - **Embedded Library:** `pip install llm-resilience-gateway` (only depends on `pydantic>=2.0`; works zero-infra in-memory or distributed with Redis).
  - **Standalone Proxy:** `pip install llm-resilience-gateway[server]` for `/v1/complete` and OpenAI-compatible `/v1/chat/completions`.
- **Pluggable Adapters:** Register any custom provider (vLLM, Ollama, Azure OpenAI, internal mock) by implementing `LLMProviderAdapter`.

## Quick Start (Embedded in Your App)
```python
import asyncio
from llm_gateway import CanonicalMessage, CanonicalRequest, GatewayConfig, LLMResilienceGateway, OpenAIAdapter, BedrockAdapter

config = GatewayConfig.from_dict({
    "tiers": {
        "tier1_reasoning": {
            "max_fallback_hops": 3,
            "routes": [
                {"provider": "openai", "model": "gpt-4o", "family": "openai", "regions": ["us"], "baa": False, "cost_in": 2.5, "cost_out": 10.0},
                {"provider": "bedrock", "model": "anthropic.claude-3-7-sonnet", "family": "anthropic", "regions": ["us", "eu"], "baa": True, "cost_in": 3.0, "cost_out": 15.0},
            ],
        }
    }
})

gateway = LLMResilienceGateway(config)
gateway.register_adapter(OpenAIAdapter(api_key="..."))
gateway.register_adapter(BedrockAdapter(region_name="eu-central-1"))

resp = asyncio.run(gateway.complete(
    CanonicalRequest(
        tenant_id="acme-corp",
        capability_tier="tier1_reasoning",
        messages=[CanonicalMessage.text("user", "Summarize clause 4.2")],
    )
))
```

## Architecture Decisions & Enforced Diagrams
See [`ARCHITECTURE_DECISIONS.md`](./ARCHITECTURE_DECISIONS.md) for the complete Low-Level Design (LLD), Redis key namespaces with mandatory TTLs, OpenTelemetry GenAI span attributes, Failure Matrix, and CI-enforced Mermaid architecture diagrams.

```mermaid
flowchart LR
    Req["CanonicalRequest"] --> GW["LLMResilienceGateway"]
    GW --> Adapter["LLMProviderAdapter"]
    GW --> Store["StateStorePort"]
```

## CI/CD & Strict Validation
Run the full local CI pipeline (syntax/lint/type checks, Hexagonal boundary & Mermaid diagram enforcement, YAML config validation, and test suite):
```bash
./scripts/ci_check.sh
```

## Running Tests
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
