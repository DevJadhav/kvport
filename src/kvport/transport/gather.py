"""Gather source content onto the receiver grid. No head or dim mixing."""

from __future__ import annotations

import torch
from torch import Tensor

from kvport.types import SparseOperator


def gather_kv(
    keys: Tensor,
    values: Tensor,
    op: SparseOperator,
) -> tuple[Tensor, Tensor]:
    """K: argmax 1:1 gather (norm-preserving). V: row-normalized mix when nnz>1 per row."""
    k_out = gather(keys, op)
    unique_rows = torch.unique(op.row) if op.row.numel() else op.row
    if op.row.numel() and unique_rows.numel() < op.row.numel():
        v_out = gather_weighted(values, op)
    else:
        v_out = gather(values, op)
    return k_out, v_out


def gather(cache: Tensor, op: SparseOperator) -> Tensor:
    """
    cache: [..., T_s, D]  (heads may lead: [H, T_s, D] or [L, H, T_s, D] or [B, H, T_s, D])
    returns the same leading dims with T_t replacing T_s.
    """
    if cache.ndim < 2:
        raise ValueError("cache must be at least [T, D]")
    t_s = cache.shape[-2]
    if t_s != op.shape[1]:
        raise ValueError(f"cache T_s={t_s} != operator T_s={op.shape[1]}")
    t_t = op.shape[0]
    idx = op.row_to_col()
    clamped = idx.clone()
    clamped[clamped < 0] = 0
    out = cache.index_select(dim=-2, index=clamped.to(device=cache.device))
    if (idx < 0).any():
        out = out.clone()
        out[..., idx < 0, :] = 0
    if not torch.isfinite(out).all():
        raise RuntimeError("gather produced NaN/Inf")
    assert out.shape[-2] == t_t
    return out


def gather_weighted(cache: Tensor, op: SparseOperator) -> Tensor:
    """Row-normalized mix (values under overlap). Keys should use gather() of argmax.

    Vectorized: one ``index_add_`` over the COO entries instead of a Python loop
    over every nnz (the loop cost ~0.4 s per cross-family handoff at T=1024).
    """
    t_t, t_s = op.shape
    leading = cache.shape[:-2]
    d = cache.shape[-1]
    flat = cache.reshape(-1, t_s, d).to(torch.float32)
    out = torch.zeros(flat.shape[0], t_t, d, dtype=flat.dtype, device=cache.device)
    if op.row.numel():
        row = op.row.to(device=cache.device, dtype=torch.long)
        col = op.col.to(device=cache.device, dtype=torch.long)
        w = op.weight.to(device=cache.device, dtype=flat.dtype)
        contrib = flat.index_select(1, col) * w.view(1, -1, 1)
        out.index_add_(1, row, contrib)
    return out.reshape(*leading, t_t, d).to(dtype=cache.dtype)


def dense_matrix(op: SparseOperator) -> Tensor:
    mat = torch.zeros(op.shape, dtype=torch.float32)
    if op.row.numel():
        mat[op.row, op.col] = op.weight
    return mat
