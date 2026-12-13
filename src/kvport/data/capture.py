"""Frozen-feature capture into CanonicalCache."""

from __future__ import annotations

from torch import Tensor

from kvport.types import CanonicalCache, FrozenModelAdapter, TokenGrid


def extract(
    adapter: FrozenModelAdapter, grid: TokenGrid, q_positions: Tensor | None = None
) -> CanonicalCache:
    cache = adapter.capture(grid, q_positions=q_positions)
    kv = cache.kv
    if kv.ndim != 6:
        raise ValueError(f"capture must return [L,2,B,H,T,D], got {tuple(kv.shape)}")
    return cache
