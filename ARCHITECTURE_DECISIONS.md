# Architecture Decision Records (ADRs) — Multi-Provider LLM Resilience Gateway

This document captures the complete **Low-Level Design (LLD)** and architectural rationale behind `llm-resilience-gateway`, synthesized from **Module 4 / Day 37 (Low-Level Design of the Multi-Provider LLM Gateway)** and its underlying resilience pillars. Every decision explains **what** we built, **why** we chose it over naive alternatives, and **how** an engineer can operate or debug it at 3:00 AM.

---

## ADR-001: Hexagonal Architecture (Ports & Adapters) & Canonical Message AST

### Decision
Structure the gateway as a clean Hexagonal Python package (`llm_gateway/`) where the domain core (`domain/ast.py`, `domain/errors.py`) has **zero vendor SDK imports**. All external LLM providers implement a single driven port (`LLMProviderAdapter` Protocol) and translate to/from a vendor-neutral **Canonical Message AST** (`CanonicalRequest`, `CanonicalMessage`, `TextBlock`, `ThinkingBlock`, `ToolUseBlock`, `ToolResultBlock`, `CanonicalResponse`).

### Rationale (Why We Did This)
- **Zero Vendor Lock-In:** OpenAI, Anthropic, AWS Bedrock, Google Gemini, and OpenRouter each use incompatible wire formats (e.g., OpenAI `role: "developer"` + `tool_calls` vs. Anthropic top-level `system` + strict alternating `user`/`assistant` turns + signed `thinking` blocks vs. Gemini `system_instruction` + `model` role). Leaking `openai.types.ChatCompletion` into application code forces `if provider == ...` branching across the entire codebase.
- **Seamless Mid-Conversation Failover:** If Turn 3 fails on OpenAI and fails over to AWS Bedrock Claude, `AnthropicAdapter.translate_messages()` automatically extracts system prompts to top-level and merges consecutive tool results into a single `user` block, while `OpenAIAdapter.translate_messages()` strips Anthropic `ThinkingBlock` signatures cleanly.
- **Open-Source Extensibility:** Any user adopting this gateway can plug in a custom provider (self-hosted vLLM, Ollama, Azure OpenAI, or an internal mock) by implementing a single `complete()` method on `LLMProviderAdapter`.
- **Fast Offline Testing:** Unit tests and CI chaos suites run in milliseconds against `MockProviderAdapter` with zero network calls or API bills.

---

## ADR-002: Dual-Mode Open-Source Packaging (Embedded Library + Optional Standalone Proxy)

### Decision
Build `llm-resilience-gateway` primarily as an **embeddable Python SDK** (`pip install llm-resilience-gateway`, requiring only `pydantic>=2.0`), with an **optional standalone FastAPI proxy** (`[server]` extra) exposing `/v1/complete` and OpenAI-compatible `/v1/chat/completions`.

### Rationale (Why Custom & Embeddable Instead of Deploying LiteLLM Blindly)
- **Eliminate Extra Network Hops:** For Python/FastAPI/Temporal/LangGraph applications, embedding `LLMResilienceGateway` in-process avoids adding an unnecessary synchronous HTTP proxy hop (protecting p99 tail latency and composite series availability $A_{total} = \prod A_i$).
- **Full Control Over Enterprise Resilience:** Owning the router guarantees exact control over:
  1. Layered Connect vs. TTFT vs. Inter-Chunk vs. Total deadlines.
  2. AWS Bedrock in-stream `HTTP 200 OK` `ThrottlingException` / `ModelStreamErrorException` normalization.
  3. Per-tenant data residency & HIPAA BAA hard compliance filters executed *before* utility scoring.
  4. Declarative Tool Intent separation (zero duplicate mutating tool side effects during retries).
  5. Tier-locked FinOps spillover guards preventing silent 20x batch cost spikes.
- **Polyglot Support:** Teams using Node.js, Go, Rust, or Java can still run the included FastAPI server (`Dockerfile` / `docker-compose.yml`) and point their existing OpenAI SDKs at `/v1/chat/completions`.

---

## ADR-003: The 6-Stage Request Lifecycle Pipeline & Acyclic DAG Fallbacks

### Decision
Every `CanonicalRequest` flows through a deterministic **6-stage internal pipeline** inside `LLMResilienceGateway`, protected by a runtime `visited_routes: set[tuple[str, str]]` set and `max_fallback_hops` ceiling (default `3`).

```text
CanonicalRequest
  -> Stage 1: Tenant TPM Rate Limit + Cost Budget + Singleflight Coalescing
  -> Stage 2: Hard Compliance Filter + Circuit Breaker Check + Acyclic visited_routes
  -> Stage 3: Multi-Objective Utility Scorer + Prompt Adapter + Canonical Schema Compiler
  -> Stage 4: Per-Provider Bulkhead + Layered Timeouts + p95-Delayed Hedged Execution
  -> Stage 5: Error Normalizer + Silent Degradation Guard + 1x Schema Repair + Context-Overflow Recovery
  -> Stage 6: Emit OpenTelemetry GenAI Span + Reconcile Actual Tokens + Update EWMA & CB
```

### Rationale
- **Loop Prevention:** Even if an operator commits a cyclic YAML config or dynamic context-overflow re-routing points back to an earlier route, asserting `(provider, model) not in visited_routes` and capping `max_fallback_hops <= 3` mathematically guarantees termination.
- **3:00 AM Debuggability:** Separating concerns into 6 explicit stages means on-call engineers immediately know whether a request was rejected at Stage 1 (rate limit), filtered at Stage 2 (compliance/CB), timed out at Stage 4 (bulkhead/TTFT), or caught at Stage 5 (silent degradation).

---

## ADR-004: 5-Class Provider Error Normalization (HTTP, gRPC & Mid-Stream 200 OK)

### Decision
Never use blanket `except Exception:` for LLM failover. Map every raw vendor exception (HTTP status, gRPC status, and mid-stream SSE/Bedrock event frames) into canonical `ErrorClass` values inside `ProviderErrorNormalizer`:
- `TRANSIENT_PROVIDER`: `500/502/503/504/529`, TCP resets, TTFT timeouts, `ModelStreamErrorException`, `UNAVAILABLE`, `DEADLINE_EXCEEDED`.
- `RATE_LIMIT_QUOTA`: `429`, Bedrock `ThrottlingException`, Gemini `RESOURCE_EXHAUSTED`, `insufficient_quota`.
- `CONTEXT_OVERFLOW`: `context_length_exceeded`, Bedrock `ValidationException` ("too long").
- `CAPABILITY_MISMATCH`: Unsupported JSON Schema keyword or tool feature dialect error.
- `NON_RETRYABLE_APP`: `400` malformed application bug (e.g., negative `max_tokens`), `499` client cancel, genuine safety refusal.

### Rationale
- **Stop Application Bugs from Tripping All 5 Circuits:** If a developer passes `max_tokens=-50`, naive failover hits all 5 providers with `400`, multiplying latency 5x and tripping all 5 circuit breakers. `NON_RETRYABLE_APP` aborts immediately on Attempt 1 with zero circuit-breaker impact.
- **Catch Mid-Stream HTTP 200 Errors:** AWS Bedrock (`InvokeModelWithResponseStream`) and OpenAI SSE return `HTTP 200 OK` immediately when opening the stream, then emit `ThrottlingException` or `server_error` inside the stream body. Normalizing stream exceptions identically to HTTP errors prevents silent partial-response failures.
- **Auth Failures (`401/403`):** Treated as provider-scoped failover triggers (because backup providers use independent credentials/IAM roles) while paging SRE to rotate the expired key.

---

## ADR-005: Layered Timeout Engineering, Full Jitter & 10% Retry Token Budgets

### Decision
1. Enforce **four layered timeouts** per tier (`TimeoutConfig`): `connect_ms` (2000ms) < `ttft_ms` (5000ms) < `inter_chunk_ms` (5000ms) < `total_ms` (30000ms).
2. Configure underlying vendor SDK clients with `max_retries=0` / `max_attempts=1` (**single-layer retry policy** — the Gateway owns retries).
3. Use AWS Builders' Library **Full Jitter** ($t_{sleep} = U(0, \min(T_{max}, T_{base} \cdot 2^k))$) only for short `Retry-After < 2s` waits; for longer `Retry-After` (e.g., 15s), fail over immediately.
4. Enforce a sliding 60-second **10% Retry Token Budget** (`RetryBudget`).

### Rationale
- **Fast Hangs Beat Slow Hangs:** A single 60-second HTTP timeout pins worker slots until the ALB returns `504` before failover ever starts. A 4–5s TTFT timeout detects hangs early and fails over while the user stays within SLA.
- **Prevent 27x Retry Storms:** Stacking 3 retries across 3 service layers amplifies outage load by $3^3 = 27\times$. Retrying at one layer with a 10% Retry Budget caps worst-case load amplification at $1.1\times$, while Full Jitter breaks synchronized thundering-herd waves.

---

## ADR-006: Distributed Sliding-Window Circuit Breakers & Per-Provider Bulkheads

### Decision
- **Circuit Breaker (`CircuitBreakerStore`):** Tracks per-`(provider, model)` outcomes over a 30-second sliding window (`ZSet`), requiring `min_calls >= 20` before tripping `CLOSED -> OPEN` on either:
  - **Failure Rate > 20%** (`TRANSIENT_PROVIDER`, `RATE_LIMIT_QUOTA`, `SILENT_DEGRADATION`), OR
  - **Slow-Call Rate > 50%** (TTFT > `ttft_ms` — catches HTTP 200 brownouts!).
- **Recovery State Machine:** `CLOSED -> OPEN (30s cooldown) -> HALF_OPEN (3 probes) -> RAMPING (10% -> 25% -> 50% -> 100%) -> CLOSED`.
- **Bulkheads (`BulkheadPool`):** Per-provider `asyncio.Semaphore` capping concurrent in-flight requests per vendor.

### Rationale
- **Sub-Millisecond Failover Once Tripped:** Instead of every user wasting 5 seconds timing out on a dead provider, an `OPEN` circuit skips the provider in `<1ms`.
- **Brownout Protection:** Providers frequently degrade to 20-second TTFT while still returning `HTTP 200 OK`. Slow-call triggers catch gray failures automatically.
- **Watertight Concurrency Compartments:** Per Little's Law ($L = \lambda W$), if Gemini slows down 10x, open requests jump 10x. Without per-provider bulkheads, stalled Gemini coroutines exhaust shared sockets/memory and starve healthy OpenAI and Bedrock requests.
- **No Recovery Thundering Herd:** Gradual `RAMPING` (10% -> 25% -> 50% -> 100%) prevents slamming a freshly recovered provider with 100% traffic and immediately re-tripping `429`s.

---

## ADR-007: Two-Stage Routing — Hard Compliance Filter Before Utility Scoring, EWMA & Hedging

### Decision
Routing executes strictly in **two stages**:
1. **Stage 1 — `CompliancePolicyFilter` (Non-Negotiable):** Physically removes any candidate that violates tenant data residency (`allowed_regions`), HIPAA `requires_baa`, `requires_zdr`, required capabilities, tier-locked FinOps rules, per-request `max_cost_usd`, `visited_routes`, or `OPEN` circuit breakers.
2. **Stage 2 — `MultiObjectiveScorer`:** Ranks only compliant survivors using:
   $$U(m) = w_q \cdot Q(m) - w_c \cdot \tilde{C}(m) - w_l \cdot \tilde{L}_{EWMA}(m) + \text{sticky\_bonus}$$
   where live TTFT is tracked via Exponentially Weighted Moving Average ($EWMA_t = \alpha \cdot L_t + (1 - \alpha) \cdot EWMA_{t-1}$, $\alpha = 0.2$).
3. **p95-Delayed Hedged Requests (`HedgedExecutor`):** For pure read-only interactive calls (`allow_hedging=True` and no mutating tools), fire a secondary request *only* if the primary hasn't responded by `p95_hedge_delay_ms` (e.g., 2000ms), cancel the loser on first completion, and auto-disable hedging if retry/hedge ratio exceeds 8%.

### Rationale
- **Compliance Always Overrides Cost & Latency:** An EU-pinned German bank (`allowed_regions=["eu"]`) can never have PII illegally routed to a cheaper US OpenAI endpoint.
- **Preserving Provider Prefix Caching:** Adding a `sticky_session_bonus` (+0.08) for `thread_id` prevents flapping between providers on minor 30ms latency jitter, preserving 50%–90% GPU KV-cache prefix discounts across multi-turn conversations.
- **Tail-Latency Slashing at ~5% Cost:** Waiting until p95 before firing a hedged request cuts p99 latency by 50%–75% while adding only ~5% extra inference load.

---

## ADR-008: Complete Redis Key Namespace Specification & Fail-Open Fallback

### Decision
Every Redis key uses the `gw:*` namespace with a **mandatory bounded TTL** (`store/redis_keys.py`). `ResilientRedisStateStore` wraps `redis.asyncio` with an automatic **fail-open fallback** to `InMemoryStateStore`.

| Key Pattern | Data Type | Mandatory TTL | Purpose |
| :--- | :--- | :--- | :--- |
| `gw:rl:tpm:{tenant_id}` | Hash (`tokens`, `last_ms`) | **180s** | Atomic Lua Token Bucket for tenant TPM |
| `gw:rl:prov:{provider}:{model}` | Hash (`tokens`, `last_ms`) | **180s** | Predictive provider quota shaping |
| `gw:cb:state:{provider}:{model}` | String (`CLOSED\|OPEN\|HALF_OPEN\|RAMPING`) | **300s** | Distributed Circuit Breaker state |
| `gw:cb:win:{provider}:{model}` | ZSet (`ts -> outcome`) | **60s** | 30s sliding window error & slow-call counts |
| `gw:ewma:ttft:{provider}:{model}` | String (float ms) | **600s** | Dynamic EWMA TTFT latency tracker |
| `gw:sf:lock:{tenant}:{acl}:{hash}` | String (`owner_id`) | **30s** | Singleflight in-flight deduplication lock |

### Rationale
- **Zero Memory Leaks:** Omitting TTLs on dynamic `tenant_id` or `prompt_hash` keys causes Redis to hit `maxmemory` and evict critical circuit-breaker keys unpredictably.
- **Atomic Lua Token Buckets:** Executing `GET` then `DECRBY` in Python creates a check-then-act race condition across concurrent pods. Running the Token Bucket in a single Redis Lua script makes consumption indivisible, with post-call reconciliation refunding `(estimated_tokens - actual_tokens)`.
- **Redis Must Never Be a SPOF:** If ElastiCache fails over for 45 seconds, failing open to local per-process `InMemoryStateStore` (while emitting `redis_fallback_active` warnings) prevents 100% application downtime.

---

## ADR-009: Quality Preservation Across Model Switches

### Decision
1. **`PromptAdapterRegistry`:** Store prompts as structured `SemanticPrompt` objects and render family-specific syntax at runtime (XML `<instructions>/<documents>/<query>` for Claude, Markdown `##` headers for OpenAI, static context-first for Gemini).
2. **`SchemaCompiler`:** Compile one canonical Pydantic v2 model into OpenAI Strict Mode (`additionalProperties: false`, all keys in `required`), Anthropic Forced Tool Use, or Gemini `response_schema`, paired with local Pydantic validation and **1x local self-repair** appending the exact `ValidationError` before failing over.
3. **`SilentDegradationGuard`:** Run a `<1ms` deterministic sanity check on every `HTTP 200 OK` response catching empty strings, `finish_reason == "length"` truncation, consecutive n-gram repetition loops, and low zlib entropy (<0.12 compression ratio).

### Rationale
- Copying a GPT-tuned prompt verbatim to Claude or Llama drops accuracy by 10%–25%.
- Providers frequently suffer silent quantization/checkpoint regressions that return `HTTP 200 OK` garbage while status pages stay green; catching these deterministically triggers failover and circuit-breaker protection automatically.

---

## ADR-010: Idempotency, Singleflight, FinOps Ceilings & 4-Level Graceful Degradation

### Decision
- **Singleflight Coalescing (`SingleflightCoalescer`):** Coalesces identical concurrent in-flight requests into 1 upstream LLM call, keyed strictly by `(tenant_id, acl_group_hash, prompt_hash)`.
- **Tool-Intent Separation:** The gateway is strictly pure reasoning — it returns declarative `tool_intents: list[ToolUseBlock]` and NEVER executes mutating side effects inside the retry loop.
- **Tier-Locked FinOps Guards:** Batch workloads (`workload_class="batch"`) and tiers with `allow_up_tier=False` can NEVER silently fail over from a `$0.15/1M` fast model to a `$15/1M` frontier model.
- **4-Level Graceful Degradation (`GracefulDegradationHandler`):**
  - **Level 0:** Full AI.
  - **Level 1:** Deterministic/cached/BM25+pgvector retrieval hook (`level1_hook`).
  - **Level 2:** Async store-and-forward queue deferral (`level2_defer_hook`) for batch workloads.
  - **Level 3:** Fast-fail RFC 9457 `503 Service Unavailable` + `Retry-After: 60`.

### Rationale
- Keying Singleflight by `(tenant_id, acl_group_hash, prompt_hash)` prevents cross-tenant or cross-clearance data leaks while collapsing 40 identical clicks into 1 LLM bill.
- Tier-locking prevents a 2:00 AM `gpt-4o-mini` outage from silently burning 20x–100x budget on frontier models during nightly batch jobs.
- When all 5 providers are down simultaneously (Failure Scenario #4), users still get deterministic search results or clean async queuing instead of hanging sockets and lost workflows.

---

## ADR-011: OpenTelemetry GenAI Semantic Conventions & Complete Failure Matrix

### Decision
Every gateway attempt emits an OpenTelemetry span (`llm.complete`) populated with standardized **OpenTelemetry GenAI Semantic Conventions** (`observability/telemetry.py`):
- `gen_ai.system`: `"openai" | "aws.bedrock" | "anthropic" | "gcp.vertex_ai" | "openrouter"`
- `gen_ai.request.model` & `gen_ai.response.model`
- `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.cached_tokens`
- `gateway.tenant_id`, `gateway.workflow_id`, `gateway.capability_tier`
- `gateway.llm.fallback_triggered` (`bool`), `gateway.llm.attempt_number` (`int`), `gateway.llm.cost_usd` (`float`), `gateway.llm.ttft_ms` (`float`)

### Complete Gateway Failure Matrix (Day 37 LLD §3.6)

| Failure Condition | Normalizer Class | CB Impact? | Immediate Gateway Action |
| :--- | :--- | :--- | :--- |
| OpenAI `503` / `502` | `TRANSIENT_PROVIDER` | **Yes (+1 fail)** | Fail over immediately to next compliant route |
| Bedrock `ThrottlingException` (in-stream) | `RATE_LIMIT_QUOTA` | **Yes (+1 fail)** | Route to next provider; update provider TPM bucket |
| `TTFT > 5000ms` | `TRANSIENT_PROVIDER` | **Yes (+1 slow)** | Abort socket; fail over (or hedge at 2000ms) |
| `context_length_exceeded` | `CONTEXT_OVERFLOW` | **No** | Route to 1M-context tier (`tier3_long_context`) or compact |
| Invalid Pydantic JSON | `SCHEMA_VALIDATION` | **Soft** | 1x local repair retry with `ValidationError` -> failover |
| `HTTP 200` empty / repetition loop | `SILENT_DEGRADATION` | **Yes (+1 fail)** | Reject garbage output -> fail over to next DAG route |
| `400` negative `max_tokens` / app bug | `NON_RETRYABLE_APP` | **No** | Abort immediately; alert developer |
| All 5 Circuits `OPEN` | `ALL_PROVIDERS_DOWN` | **All OPEN** | SEV-1 alert; Level 1 / 2 / 3 Graceful Degradation |

---

## Architecture Diagrams (Enforced by CI)

These diagrams are **validated in CI** by `scripts/validate_architecture.py`, which checks Mermaid syntax, Hexagonal import boundaries, and symbol anti-drift against `src/llm_gateway/`.

### 1. Hexagonal Architecture (Ports & Adapters)

```mermaid
flowchart LR
    App["Python App or HTTP Client"] --> GW["LLMResilienceGateway"]
    Server["FastAPI Proxy Server"] --> GW

    subgraph Core["Hexagonal Core (Zero Vendor SDK Imports)"]
        GW --> AST["CanonicalRequest / CanonicalResponse"]
        GW --> PortLLM["LLMProviderAdapter (Port)"]
        GW --> PortStore["StateStorePort (Port)"]
    end

    subgraph Adapters["Driven Provider Adapters"]
        OpenAI["OpenAIAdapter"] -.-> PortLLM
        Anthropic["AnthropicAdapter"] -.-> PortLLM
        Bedrock["BedrockAdapter"] -.-> PortLLM
        Gemini["GeminiAdapter"] -.-> PortLLM
        OpenRouter["OpenRouterAdapter"] -.-> PortLLM
        Mock["MockProviderAdapter"] -.-> PortLLM
    end

    subgraph Stores["State Store Backends"]
        Mem["InMemoryStateStore"] -.-> PortStore
        Redis["ResilientRedisStateStore"] -.-> PortStore
        Redis -->|fail-open| Mem
    end
```

### 2. 6-Stage Request Lifecycle Pipeline

```mermaid
flowchart TD
    Req["CanonicalRequest"] --> S1["Stage 1: RateLimiterStore & SingleflightCoalescer"]
    S1 --> S2["Stage 2: CompliancePolicyFilter & CircuitBreakerStore"]
    S2 --> S3["Stage 3: MultiObjectiveScorer & PromptAdapterRegistry & SchemaCompiler"]
    S3 --> S4["Stage 4: BulkheadPool & Layered Timeouts & HedgedExecutor"]
    S4 --> S5["Stage 5: ProviderErrorNormalizer & SilentDegradationGuard & 1x Repair"]
    S5 --> S6["Stage 6: GatewayTelemetry & Token Reconciliation & EWMA Update"]
    S5 -->|all providers down| Deg["GracefulDegradationHandler"]
    S6 --> Resp["CanonicalResponse"]
```

### 3. Circuit Breaker State Machine

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> OPEN: "fail_rate > 20% or slow_rate > 50%"
    OPEN --> HALF_OPEN: "open_cooldown_sec elapsed"
    HALF_OPEN --> OPEN: "probe fails or slow"
    HALF_OPEN --> RAMPING: "half_open_probes_required OK"
    RAMPING --> OPEN: "any failure"
    RAMPING --> CLOSED: "10% -> 25% -> 50% -> 100% OK"
```
