"""Batched mapper apply: one matmul per receiver layer for K and V. Eager, bf16."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from kvport.mappers.bundle import MapperBundle


def apply_layer_loop(
    x: Tensor,
    bundle: MapperBundle,
    layer: int,
    n_heads: int = 8,
) -> tuple[Tensor, Tensor]:
    """Reference loop over heads. x: [T, d_in] or [B, T, d_in] → K,V [B, H, T, D]."""
    squeezed = False
    if x.ndim == 2:
        x = x.unsqueeze(0)
        squeezed = True
    x32 = x.to(torch.float32)
    ks = []
    vs = []
    for h in range(n_heads):
        wk = torch.as_tensor(
            bundle.weights[bundle.key(layer, h, "K")], dtype=torch.float32, device=x32.device
        )
        bk = torch.as_tensor(
            bundle.biases[bundle.key(layer, h, "K")], dtype=torch.float32, device=x32.device
        )
        wv = torch.as_tensor(
            bundle.weights[bundle.key(layer, h, "V")], dtype=torch.float32, device=x32.device
        )
        bv = torch.as_tensor(
            bundle.biases[bundle.key(layer, h, "V")], dtype=torch.float32, device=x32.device
        )
        ks.append(x32 @ wk + bk)
        vs.append(x32 @ wv + bv)
    k = torch.stack(ks, dim=1)
    v = torch.stack(vs, dim=1)
    if squeezed:
        return k, v
    return k, v


def apply_layer(
    x: Tensor,
    bundle: MapperBundle,
    layer: int,
    n_heads: int = 8,
) -> tuple[Tensor, Tensor]:
    """One batched matmul [H,T,d_s] × [H,d_s,D] for K and V."""
    if x.ndim == 2:
        x = x.unsqueeze(0)
    x32 = x.to(torch.float32)
    b, t, d_in = x32.shape
    wk = torch.stack(
        [
            torch.as_tensor(
                bundle.weights[bundle.key(layer, h, "K")], dtype=torch.float32, device=x32.device
            )
            for h in range(n_heads)
        ]
    )
    wv = torch.stack(
        [
            torch.as_tensor(
                bundle.weights[bundle.key(layer, h, "V")], dtype=torch.float32, device=x32.device
            )
            for h in range(n_heads)
        ]
    )
    bk = torch.stack(
        [
            torch.as_tensor(
                bundle.biases[bundle.key(layer, h, "K")], dtype=torch.float32, device=x32.device
            )
            for h in range(n_heads)
        ]
    )
    bv = torch.stack(
        [
            torch.as_tensor(
                bundle.biases[bundle.key(layer, h, "V")], dtype=torch.float32, device=x32.device
            )
            for h in range(n_heads)
        ]
    )
    # [B, T, d_s] → [B, H, T, d_s] × [H, d_s, D]
    x_h = x32.unsqueeze(1).expand(b, n_heads, t, d_in)
    k = torch.matmul(x_h, wk) + bk.view(1, n_heads, 1, -1)
    v = torch.matmul(x_h, wv) + bv.view(1, n_heads, 1, -1)
    return k, v


def _stack_role(
    bundle: MapperBundle, layer: int, role: str, n_heads: int, device: Any
) -> tuple[Tensor, Tensor]:
    def _t(d: dict[str, Any], h: int) -> Tensor:
        return torch.as_tensor(d[bundle.key(layer, h, role)], dtype=torch.float32, device=device)

    w = torch.stack([_t(bundle.weights, h) for h in range(n_heads)])
    b = torch.stack([_t(bundle.biases, h) for h in range(n_heads)])
    return w, b


def _matmul_heads(x: Tensor, w: Tensor, b: Tensor, n_heads: int) -> Tensor:
    if x.ndim == 2:
        x = x.unsqueeze(0)
    x32 = x.to(torch.float32)
    bsz, t, d_in = x32.shape
    x_h = x32.unsqueeze(1).expand(bsz, n_heads, t, d_in)
    return torch.matmul(x_h, w) + b.view(1, n_heads, 1, -1)


def apply_layer_kv(
    x_k: Tensor,
    x_v: Tensor,
    bundle: MapperBundle,
    layer: int,
    n_heads: int = 8,
) -> tuple[Tensor, Tensor]:
    """Map K from ``x_k`` and V from ``x_v`` for one receiver layer.

    The K and V ridge maps in a bundle are fit on *different* source features —
    gathered source K for ``W_l*_h*_K``, gathered source V for ``W_l*_h*_V``
    (see ``cloud/cross_family.run_cross_family_fit_shard``). Feeding both maps the K gather (what
    ``apply_layer`` does when the caller passes a K-only ``x``) produces a valid K
    but a garbage V. Cross-family injection must use this and pass each gather.
    """
    dev = x_k.device
    wk, bk = _stack_role(bundle, layer, "K", n_heads, dev)
    wv, bv = _stack_role(bundle, layer, "V", n_heads, dev)
    return _matmul_heads(x_k, wk, bk, n_heads), _matmul_heads(x_v, wv, bv, n_heads)
