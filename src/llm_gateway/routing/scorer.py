"""Stage 2 Multi-Objective Utility Scorer + EWMA TTFT Tracker (Day 31 & 37)."""

from __future__ import annotations

from collections import OrderedDict

from llm_gateway.config.schema import RouteConfig, UtilityWeights
from llm_gateway.ports.store import StateStorePort
from llm_gateway.store.redis_keys import RedisKeys, RedisTTLs


class MultiObjectiveScorer:
    """Ranks compliant candidate routes by U(m) = w_q*Q - w_c*C_norm - w_l*L_norm."""

    DEFAULT_TTFT_MS = 1000.0

    def __init__(
        self,
        store: StateStorePort,
        ewma_alpha: float = 0.2,
        sticky_session_bonus: float = 0.08,
        max_session_entries: int = 10_000,
    ) -> None:
        self._store = store
        self._alpha = ewma_alpha
        self._sticky_bonus = sticky_session_bonus
        self._max_session_entries = max(1, max_session_entries)
        self._session_affinity: OrderedDict[str, tuple[str, str]] = OrderedDict()

    async def get_ewma_ttft(self, provider: str, model: str) -> float:
        raw = await self._store.get(RedisKeys.ewma_ttft(provider, model))
        if raw is None:
            return self.DEFAULT_TTFT_MS
        try:
            return float(raw)
        except ValueError:
            return self.DEFAULT_TTFT_MS

    async def update_ewma_ttft(self, provider: str, model: str, observed_ttft_ms: float) -> float:
        prev = await self.get_ewma_ttft(provider, model)
        updated = self._alpha * observed_ttft_ms + (1.0 - self._alpha) * prev
        await self._store.set(
            RedisKeys.ewma_ttft(provider, model), f"{updated:.2f}", ttl_sec=RedisTTLs.EWMA_TTFT
        )
        return updated

    def pin_session(self, thread_id: str | None, route: RouteConfig) -> None:
        if not thread_id:
            return
        if thread_id in self._session_affinity:
            self._session_affinity.move_to_end(thread_id)
        self._session_affinity[thread_id] = route.route_id()
        while len(self._session_affinity) > self._max_session_entries:
            self._session_affinity.popitem(last=False)

    async def rank_routes(
        self,
        routes: list[RouteConfig],
        weights: UtilityWeights,
        estimated_input_tokens: int,
        max_tokens: int,
        thread_id: str | None = None,
    ) -> list[RouteConfig]:
        if len(routes) <= 1:
            return list(routes)

        costs = [r.estimate_cost_usd(estimated_input_tokens, max_tokens) for r in routes]
        latencies = [await self.get_ewma_ttft(r.provider, r.model) for r in routes]

        max_cost = max(costs) or 1e-6
        max_lat = max(latencies) or 1.0
        pinned = self._session_affinity.get(thread_id) if thread_id else None
        if pinned is not None and thread_id is not None:
            self._session_affinity.move_to_end(thread_id)

        scored: list[tuple[float, RouteConfig]] = []
        for route, cost, lat in zip(routes, costs, latencies, strict=True):
            c_norm = cost / max_cost
            l_norm = lat / max_lat
            utility = (
                weights.w_quality * route.quality_score - weights.w_cost * c_norm - weights.w_latency * l_norm
            )
            # Session-sticky affinity preserves Provider Prefix Caching (Day 20 & Day 31)
            if pinned and route.route_id() == pinned:
                utility += self._sticky_bonus
            scored.append((utility, route))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [route for _, route in scored]
