from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu]


def _need_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")


def test_determinism() -> None:
    _need_cuda()
    from kvport.determinism import set_determinism

    set_determinism(0)
    a = torch.randn(4, device="cuda")
    set_determinism(0)
    b = torch.randn(4, device="cuda")
    assert torch.allclose(a, b)


def test_rope_roundtrip() -> None:
    _need_cuda()
    from kvport.rope.base import apply_rotary, strip_rotary, toy_cos_sin

    t, d = 32, 128
    pos = torch.arange(t, device="cuda")
    cos, sin = toy_cos_sin(pos, d, device=pos.device)
    k = torch.randn(1, 8, t, d, device="cuda", dtype=torch.float32)
    rec = strip_rotary(apply_rotary(k, cos, sin), cos, sin)
    assert torch.allclose(rec, k, atol=1e-5, rtol=1e-5)


def test_rope_drift() -> None:
    _need_cuda()
    from kvport.rope.base import apply_rotary, strip_rotary, toy_cos_sin

    d = 128
    errs = []
    for t in (0, 1023, 4095, 8191, 16383):
        pos = torch.tensor([t], device="cuda")
        cos, sin = toy_cos_sin(pos, d, device=pos.device)
        k = torch.randn(1, d, device="cuda")
        rec = strip_rotary(apply_rotary(k, cos, sin), cos, sin)
        errs.append(float((rec - k).abs().max()))
    import numpy as np

    slope = float(np.polyfit((0, 1023, 4095, 8191, 16383), errs, 1)[0])
    assert slope < 1e-8
    assert max(errs) < 1e-4
