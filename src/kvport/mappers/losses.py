"""Attention-output and MSE losses for the residual mapper. Memory O(m T)."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def mse_loss(yhat: Tensor, y: Tensor) -> Tensor:
    return nn.functional.mse_loss(yhat, y)


def attn_output_cosine(
    q: Tensor,
    k_hat: Tensor,
    v_hat: Tensor,
    k: Tensor,
    v: Tensor,
) -> Tensor:
    """q: [H_q, m, D], k/v: [H_kv, T, D]. GQA: repeat KV heads."""
    d = q.shape[-1]
    h_q, h_kv = q.shape[0], k.shape[0]
    repeat = h_q // h_kv
    k_r = k.repeat_interleave(repeat, dim=0)
    v_r = v.repeat_interleave(repeat, dim=0)
    kh = k_hat.repeat_interleave(repeat, dim=0)
    vh = v_hat.repeat_interleave(repeat, dim=0)
    scale = d**0.5
    w_hat = torch.softmax(q @ kh.transpose(-2, -1) / scale, dim=-1)
    w = torch.softmax(q @ k_r.transpose(-2, -1) / scale, dim=-1)
    o_hat = w_hat @ vh
    o = w @ v_r
    a = o_hat.reshape(o_hat.shape[0], -1)
    b = o.reshape(o.shape[0], -1)
    denom = a.norm(dim=-1) * b.norm(dim=-1)
    cos = (a * b).sum(dim=-1) / denom.clamp_min(1e-8)
    return (1.0 - cos).mean()


def attn_logit_numel(q: Tensor, k: Tensor) -> int:
    """Softmax logits are [H_q, m, T] — linear in sampled queries m, not T²."""
    h_q, m, _d = q.shape
    _h_kv, t, _ = k.shape
    return int(h_q * m * t)


def native_attn_cosine_is_one(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    return 1.0 - attn_output_cosine(q, k, v, k, v)
