"""Assemble mapped content into a backend-injectable prefix cache."""

from __future__ import annotations

import torch
from torch import Tensor

from kvport.cache_contract.validate import ABIError, assert_layout_bhtd, validate_cache
from kvport.types import CanonicalCache, TokenGrid


def splice_bos(kv: Tensor, bos_kv: Tensor) -> Tensor:
    """Prepend exact receiver BOS row at position 0. bos_kv: [L, 2, B, H, 1, D]."""
    if bos_kv.shape[-2] != 1:
        raise ABIError("BOS fixture must have T=1")
    return torch.cat([bos_kv.to(device=kv.device, dtype=kv.dtype), kv], dim=-2)


def to_bhtd_layers(kv: Tensor) -> None:
    for layer in range(kv.shape[0]):
        assert_layout_bhtd(kv[layer, 0])


def assemble_cache(
    k_hat: Tensor,
    v_hat: Tensor,
    grid: TokenGrid,
    *,
    rope_applied: bool,
    model_revision: str,
    bos_kv: Tensor | None = None,
    capture_point: str = "post_rope",
) -> CanonicalCache:
    """k_hat/v_hat: [L, B, H, T, D] content or rotated keys."""
    kv = torch.stack([k_hat, v_hat], dim=1)
    if bos_kv is not None:
        kv = splice_bos(kv, bos_kv)
    cache = CanonicalCache(
        kv=kv,
        rope_applied=rope_applied,
        grid=grid,
        manifest_hash="",
        capture_point=capture_point,
        model_revision=model_revision,
    )
    to_bhtd_layers(cache.kv)
    validate_cache(cache)
    return cache
