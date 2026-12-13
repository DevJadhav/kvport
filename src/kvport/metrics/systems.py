"""Latency waterfall and memory accounting."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Waterfall:
    source_prefill_ms: float
    strip_ms: float
    transport_ms: float
    map_ms: float
    rope_ms: float
    inject_ms: float
    bootstrap_ms: float
    ttft_ms: float

    def total(self) -> float:
        return (
            self.source_prefill_ms
            + self.strip_ms
            + self.transport_ms
            + self.map_ms
            + self.rope_ms
            + self.inject_ms
            + self.bootstrap_ms
        )

    def sums_within(self, ttft: float, pct: float = 0.05) -> bool:
        if ttft <= 0:
            return False
        return abs(self.total() - ttft) / ttft <= pct


def flop_map_per_token(n_w: int) -> float:
    return 2.0 * n_w


def flop_prefill_per_token(p_t: float) -> float:
    return 2.0 * p_t
