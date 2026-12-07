"""Provider-Agnostic Canonical Message AST & Domain Models (Hexagonal Core).

Zero vendor SDK imports are permitted in this module. All external providers
translate to and from these canonical types inside their Driven Adapters.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field


class TextBlock(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ThinkingBlock(BaseModel):
    type: Literal["thinking"] = "thinking"
    text: str
    signature: str | None = None  # Preserved for Anthropic multi-turn verification


class ToolUseBlock(BaseModel):
    type: Literal["tool_use"] = "tool_use"
    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResultBlock(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    call_id: str
    content: str
    is_error: bool = False


ContentBlock = TextBlock | ThinkingBlock | ToolUseBlock | ToolResultBlock


class CanonicalMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    blocks: list[ContentBlock]

    @classmethod
    def text(cls, role: Literal["system", "user", "assistant", "tool"], content: str) -> CanonicalMessage:
        return cls(role=role, blocks=[TextBlock(text=content)])

    def plain_text(self) -> str:
        return "\n".join(b.text for b in self.blocks if isinstance(b, TextBlock))


class SemanticPrompt(BaseModel):
    """Structured semantic prompt rendered per model family via PromptAdapterRegistry."""

    instructions: str
    context_docs: list[str] = Field(default_factory=list)
    query: str
    few_shot_examples: list[tuple[str, str]] = Field(default_factory=list)


class TenantCompliancePolicy(BaseModel):
    """Hard compliance predicates evaluated BEFORE utility scoring."""

    allowed_regions: list[str] = Field(default_factory=lambda: ["us", "eu"])
    requires_baa: bool = False
    requires_zdr: bool = False
    allowed_providers: list[str] | None = None
    blocked_providers: list[str] = Field(default_factory=list)


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class CanonicalRequest(BaseModel):
    """Vendor-neutral LLM completion request entering the 6-stage gateway pipeline."""

    tenant_id: str = "default"
    workflow_id: str | None = None
    thread_id: str | None = None
    acl_group_hash: str = "public"
    capability_tier: str = "tier1_reasoning"
    workload_class: Literal["interactive", "batch"] = "interactive"

    messages: list[CanonicalMessage] = Field(default_factory=list)
    semantic_prompt: SemanticPrompt | None = None

    max_tokens: int = Field(default=1024, gt=0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    required_capabilities: list[str] = Field(default_factory=list)  # e.g., ["json_schema", "tools", "vision"]
    response_schema: type[BaseModel] | None = Field(default=None, exclude=True)
    tools: list[dict[str, Any]] = Field(default_factory=list)

    # FinOps & resilience controls
    max_cost_usd: float | None = None
    allow_hedging: bool = False  # Only set True for pure/idempotent read-only inference
    allow_singleflight: bool = True
    compliance: TenantCompliancePolicy = Field(default_factory=TenantCompliancePolicy)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def estimate_input_tokens(self) -> int:
        """Fast conservative local token estimate (~3.5 chars/token) when tokenizer is absent."""
        total_chars = 0
        for msg in self.messages:
            for block in msg.blocks:
                if isinstance(block, (TextBlock, ThinkingBlock)):
                    total_chars += len(block.text)
                elif isinstance(block, ToolResultBlock):
                    total_chars += len(block.content)
                elif isinstance(block, ToolUseBlock):
                    total_chars += len(json.dumps(block.arguments))
        if self.semantic_prompt:
            total_chars += len(self.semantic_prompt.instructions) + len(self.semantic_prompt.query)
            total_chars += sum(len(d) for d in self.semantic_prompt.context_docs)
        return max(1, int(total_chars / 3.5))

    def prompt_fingerprint(self) -> str:
        schema_id = None
        if self.response_schema is not None:
            schema_id = f"{self.response_schema.__module__}.{self.response_schema.__qualname__}"
        payload = {
            "tier": self.capability_tier,
            "messages": [m.model_dump() for m in self.messages],
            "semantic": self.semantic_prompt.model_dump() if self.semantic_prompt else None,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "tools": self.tools,
            "required_capabilities": sorted(self.required_capabilities),
            "response_schema": schema_id,
            "compliance": self.compliance.model_dump(),
            "max_cost_usd": self.max_cost_usd,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


class CanonicalResponse(BaseModel):
    """Vendor-neutral LLM completion response returned by the gateway."""

    text: str
    provider: str
    model: str
    finish_reason: str = "stop"
    usage: TokenUsage = Field(default_factory=TokenUsage)
    tool_intents: list[ToolUseBlock] = Field(default_factory=list)
    thinking: list[ThinkingBlock] = Field(default_factory=list)
    parsed_output: Any = None

    # Gateway telemetry metadata
    ttft_ms: float = 0.0
    total_latency_ms: float = 0.0
    cost_usd: float = 0.0
    attempt_number: int = 1
    fallback_triggered: bool = False
    degradation_level: int = 0  # 0=Full AI, 1=Cached/Heuristic, 2=Deferred, 3=Maintenance
    coalesced: bool = False
    hedged_winner: bool = False
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
