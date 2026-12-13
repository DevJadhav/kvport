"""Feature builder: concat selected source layers after gather. Order (layer, head, dim)."""

from __future__ import annotations

import hashlib

import torch
from torch import Tensor

FEATURE_ORDER: tuple[str, ...] = ("layer", "head", "dim")
DEFAULT_STRIDE = 4


def layout_hash(order: tuple[str, ...], k: int, h: int, d: int) -> str:
    payload = f"{','.join(order)}|k={k}|h={h}|d={d}"
    return hashlib.sha256(payload.encode()).hexdigest()


def layout_hash_from_head_order(head_ids: tuple[int, ...], *, k: int, d: int) -> str:
    payload = (
        f"heads={','.join(str(i) for i in head_ids)}|k={k}|d={d}|order={','.join(FEATURE_ORDER)}"
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def build_x(
    source_layers: list[Tensor],
    *,
    stride: int = DEFAULT_STRIDE,
    head_order: tuple[int, ...] | None = None,
) -> Tensor:
    """Each layer is [H, T, D]. Concat on feature axis as (layer, head, dim)."""
    if not source_layers:
        raise ValueError("no source layers")
    flats = []
    for z in source_layers:
        if z.ndim != 3:
            raise ValueError(f"expected [H, T, D] layer features, got {tuple(z.shape)}")
        h, t, d = z.shape
        if head_order is None:
            ordered = z
        else:
            if len(head_order) != h:
                raise ValueError("head_order length must match H")
            idx = torch.as_tensor(head_order, device=z.device, dtype=torch.long)
            ordered = z.index_select(0, idx)
        feat = ordered.permute(1, 0, 2).reshape(t, h * d)
        if stride > 1:
            feat = feat[::stride]
        flats.append(feat)
    return torch.cat(flats, dim=-1)
