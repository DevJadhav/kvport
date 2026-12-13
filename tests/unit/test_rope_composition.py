"""Cross-convention composition strip_source -> transport -> apply_target.

A source model's K cache is de-rotated in its own RoPE convention, gathered onto a
different (coarser) token grid via the endpoint transport, then re-rotated in a
different target convention (theta). Spec requires the composed output stay finite at
2,048 tokens with p99 per-token norm ratio (output vs. the gathered source row) in [0.1, 10].
"""

from __future__ import annotations

import torch

from kvport.rope.base import apply_rotary, compose, strip_rotary, toy_cos_sin
from kvport.transport.endpoint import EndpointTransport

SOURCE_THETA = 500_000.0  # llama31 convention
TARGET_THETA = 1_000_000.0  # qwen3 convention


def test_cross_convention_composition_2048_tokens() -> None:
    t_s, d, h = 2048, 128, 4
    s_spans = torch.stack([torch.arange(t_s), torch.arange(t_s) + 1], dim=-1)
    t_spans = torch.stack([torch.arange(t_s // 2) * 2, torch.arange(t_s // 2) * 2 + 2], dim=-1)

    k_source = torch.randn(1, h, t_s, d)
    src_pos = torch.arange(t_s)
    cos_s, sin_s = toy_cos_sin(src_pos, d, theta=SOURCE_THETA)
    k_rotated = apply_rotary(k_source, cos_s, sin_s)
    assert torch.allclose(strip_rotary(k_rotated, cos_s, sin_s), k_source, atol=1e-4)

    op = EndpointTransport().build(s_spans, t_spans)
    tgt_pos = torch.arange(op.shape[0])
    cos_t, sin_t = toy_cos_sin(tgt_pos, d, theta=TARGET_THETA)
    composed = compose(k_rotated, op, cos_s, sin_s, cos_t, sin_t, role="K")

    assert torch.isfinite(composed).all()

    src_row = k_source[0, :, op.col, :]
    src_norm = src_row.norm(dim=-1).reshape(-1)
    out_norm = composed[0].norm(dim=-1).reshape(-1)
    ratio = out_norm / src_norm.clamp_min(1e-8)
    p99 = torch.quantile(ratio, 0.99)
    assert 0.1 <= float(p99) <= 10.0
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-3), (
        "rotation must preserve per-token norm"
    )
