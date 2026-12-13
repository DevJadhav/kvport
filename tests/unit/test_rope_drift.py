"""No round-trip drift as position grows, up to the spec's 16,383 ceiling."""

from __future__ import annotations

import numpy as np
import torch

from kvport.rope.base import apply_rotary, strip_rotary, toy_cos_sin

POSITIONS = (0, 1023, 4095, 8191, 16383)


def test_rope_roundtrip_no_drift_to_16383(numerics) -> None:
    d = 128
    g = torch.Generator().manual_seed(0)
    errs = []
    for t in POSITIONS:
        pos = torch.tensor([t])
        cos, sin = toy_cos_sin(pos, d)
        k = torch.randn(1, d, generator=g)
        rec = strip_rotary(apply_rotary(k, cos, sin), cos, sin)
        errs.append(float((rec - k).abs().max()))

    slope = float(np.polyfit(POSITIONS, errs, 1)[0])
    assert slope <= numerics["fp32"]["rope_drift_slope_per_token"], (
        f"round-trip error grows with position (slope={slope:.3e}/token); RoPE convention may be drifting"
    )
    assert max(errs) < 1e-4
