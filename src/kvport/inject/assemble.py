"""Online cache assembly: apply receiver RoPE (K only), splice specials, ABI validate."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor

from kvport.inject.cache_splice import assemble_cache
from kvport.rope.base import apply_rope
from kvport.types import CanonicalCache, TokenGrid


def prepend_bos_grid(grid: TokenGrid) -> TokenGrid:
    b = grid.token_ids.shape[0]
    zeros_id = torch.zeros(b, 1, dtype=grid.token_ids.dtype)
    zeros_pos = torch.zeros(b, 1, dtype=grid.position_ids.dtype)
    sent = torch.full((b, 1, 2), -1, dtype=grid.byte_spans.dtype)
    special = torch.ones(b, 1, dtype=torch.bool)
    return replace(
        grid,
        token_ids=torch.cat([zeros_id, grid.token_ids], dim=-1),
        byte_spans=torch.cat([sent, grid.byte_spans], dim=1),
        special_mask=torch.cat([special, grid.special_mask], dim=-1),
        position_ids=torch.cat([zeros_pos, grid.position_ids + 1], dim=-1),
    )


def assemble_mapped(
    content_k: Tensor,
    content_v: Tensor,
    grid: TokenGrid,
    cos: Tensor,
    sin: Tensor,
    *,
    model_revision: str,
    bos_kv: Tensor | None = None,
    rope_policy: str = "strip_apply",
) -> CanonicalCache:
    grid_out = grid
    if bos_kv is not None and grid.length == content_k.shape[-2]:
        grid_out = prepend_bos_grid(grid)
    pos = grid_out.position_ids
    if bos_kv is not None and pos.shape[-1] == content_k.shape[-2] + 1:
        pos = pos[:, 1:]
    if rope_policy == "strip_apply":
        k = apply_rope(content_k, pos, cos, sin, role="K").to(dtype=content_k.dtype)
    elif rope_policy == "strip_no_reapply":
        k = content_k
    else:
        k = content_k
    return assemble_cache(
        k,
        content_v,
        grid_out,
        rope_applied=rope_policy != "strip_no_reapply",
        model_revision=model_revision,
        bos_kv=bos_kv,
    )
