from __future__ import annotations

import pytest
import torch

from kvport.rope.base import RopeError, apply_rope, apply_rotary, strip_rotary, toy_cos_sin

pytestmark = pytest.mark.cpu


def test_strip_is_inverse_of_apply_fp32(numerics) -> None:
    t, d = 16, 8
    pos = torch.arange(t)
    cos, sin = toy_cos_sin(pos, d)
    k = torch.randn(2, t, d)
    rec = strip_rotary(apply_rotary(k, cos, sin), cos, sin)
    rel = (rec - k).abs().max() / k.abs().max().clamp_min(1e-8)
    assert float(rel) <= numerics["fp32"]["rope_roundtrip_max_rel"]


def test_values_bypass_rope() -> None:
    pos = torch.arange(4)
    cos, sin = toy_cos_sin(pos, 8)
    v = torch.randn(1, 4, 8)
    with pytest.raises(RopeError):
        apply_rope(v, pos, cos, sin, role="V")


def test_relpos_identity(numerics) -> None:
    """Eq. 3.4: <R(m)q, R(n)k> == q^T R(n-m) k for rotate-half RoPE — only the relative
    position m-n determines the rotated inner product, not the absolute positions."""
    d = 8
    tol = numerics["fp32"]["relpos_identity"]
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, d, generator=g)
    k = torch.randn(1, d, generator=g)
    for m, n in [(0, 0), (3, 7), (10, 2), (100, 5), (1, 1000)]:
        cos_m, sin_m = toy_cos_sin(torch.tensor([m]), d)
        cos_n, sin_n = toy_cos_sin(torch.tensor([n]), d)
        lhs = (apply_rotary(q, cos_m, sin_m) * apply_rotary(k, cos_n, sin_n)).sum()

        cos_d, sin_d = toy_cos_sin(torch.tensor([n - m]), d)
        rhs = (q * apply_rotary(k, cos_d, sin_d)).sum()

        assert float((lhs - rhs).abs()) <= tol, f"relpos identity failed at (m={m}, n={n})"


def test_relpos_identity_depends_only_on_delta() -> None:
    """Two (m, n) pairs sharing the same m-n must give the same rotated inner product."""
    d = 8
    g = torch.Generator().manual_seed(1)
    q = torch.randn(1, d, generator=g)
    k = torch.randn(1, d, generator=g)
    pairs = [(0, 5), (10, 15), (100, 105)]  # all delta = -5
    values = []
    for m, n in pairs:
        cos_m, sin_m = toy_cos_sin(torch.tensor([m]), d)
        cos_n, sin_n = toy_cos_sin(torch.tensor([n]), d)
        values.append(float((apply_rotary(q, cos_m, sin_m) * apply_rotary(k, cos_n, sin_n)).sum()))
    assert max(values) - min(values) < 1e-5
