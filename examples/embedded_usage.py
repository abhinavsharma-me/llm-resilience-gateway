"""Example: Embedding LLMResilienceGateway directly inside your Python application."""

import asyncio
from typing import Literal

from pydantic import BaseModel, Field

from llm_gateway import (
    CanonicalRequest,
    GatewayConfig,
    LLMResilienceGateway,
    MockProviderAdapter,
    SemanticPrompt,
    TenantCompliancePolicy,
)


class RiskAssessment(BaseModel):
    reasoning: str = Field(description="Step-by-step clause analysis BEFORE verdict")
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


async def main() -> None:
    config = GatewayConfig.from_dict(
        {
            "tiers": {
                "tier1_reasoning": {
                    "max_fallback_hops": 3,
                    "routes": [
                        {
                            "provider": "openai",
                            "model": "gpt-4o",
                            "family": "openai",
                            "regions": ["us"],
                            "baa": False,
                            "cost_in": 2.5,
                            "cost_out": 10.0,
                        },
                        {
                            "provider": "bedrock",
                            "model": "claude-3-7-sonnet",
                            "family": "anthropic",
                            "regions": ["us", "eu"],
                            "baa": True,
                            "cost_in": 3.0,
                            "cost_out": 15.0,
                        },
                    ],
                }
            }
        }
    )

    gateway = LLMResilienceGateway(config)
    # Simulate OpenAI outage (503) while Bedrock is healthy
    gateway.register_adapter(MockProviderAdapter("openai", "openai", fault_mode="503"))
    gateway.register_adapter(
        MockProviderAdapter(
            "bedrock",
            "anthropic",
            response_text='{"reasoning": "Unlimited liability clause found.", "risk_level": "HIGH"}',
        )
    )

    resp = await gateway.complete(
        CanonicalRequest(
            tenant_id="acme-eu",
            capability_tier="tier1_reasoning",
            semantic_prompt=SemanticPrompt(
                instructions="Assess contract clause risk.",
                context_docs=["Clause 9: Vendor accepts unlimited liability."],
                query="Classify the risk level.",
            ),
            response_schema=RiskAssessment,
            compliance=TenantCompliancePolicy(allowed_regions=["us", "eu"], requires_baa=True),
        )
    )
    print(f"Served by: {resp.provider}/{resp.model} | Cost: ${resp.cost_usd} | Parsed: {resp.parsed_output}")


if __name__ == "__main__":
    asyncio.run(main())
