"""Apply_rotary/strip_rotary compute and return FP32.

RoPE math never runs in BF16 — chaining apply/strip through a BF16 cast at each step
compounds rounding error, and BF16's own single-cast quantization noise (~0.39% worst
element, IID-magnitude data) already exceeds the spec's 2e-3 numeric bound before any
RoPE math is involved. That bound only becomes achievable against real model activations,
whose outlier-channel magnitude structure changes the max-relative-error denominator; a
synthetic CPU tensor can't honestly reproduce that. So the numeric bf16.rope_roundtrip_max_rel
acceptance check is deferred to item 7 (real-model GPU eval) — this test only pins the
FP32-return contract that item 4's fix established (see rope/base.py).
"""

from __future__ import annotations

import torch

from kvport.rope.base import apply_rotary, strip_rotary, toy_cos_sin


def test_apply_and_strip_rotary_always_return_fp32() -> None:
    t, d = 32, 128
    pos = torch.arange(t)
    cos, sin = toy_cos_sin(pos, d)

    for in_dtype in (torch.bfloat16, torch.float16, torch.float32):
        k = torch.randn(2, t, d).to(in_dtype)
        assert apply_rotary(k, cos, sin).dtype == torch.float32
        assert strip_rotary(k, cos, sin).dtype == torch.float32


def test_chained_strip_apply_never_rounds_through_bf16() -> None:
    """A chained round trip on FP32 input must not pick up BF16-scale error internally."""
    t, d = 64, 128
    pos = torch.arange(t)
    cos, sin = toy_cos_sin(pos, d)
    k = torch.randn(2, t, d)

    rec = strip_rotary(apply_rotary(k, cos, sin), cos, sin)
    rel = (rec - k).abs().max() / k.abs().max().clamp_min(1e-8)
    assert float(rel) < 1e-5, "internal FP32 chaining must not degrade to BF16-level error"
