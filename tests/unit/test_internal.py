from __future__ import annotations

import pytest
import torch

from kvport.metrics.internal import (
    concentration_isotropic,
    concentration_v,
    native_attn_cosine,
    nrmse,
)

pytestmark = pytest.mark.cpu


def test_attn_cosine_is_one_for_native_cache(numerics) -> None:
    q = torch.randn(4, 8, 8)
    k = torch.randn(2, 16, 8)
    v = torch.randn(2, 16, 8)
    cos = native_attn_cosine(q, k, v)
    assert cos >= numerics["native_attn_cosine"]


def test_concentration_is_one_for_isotropic_error(numerics) -> None:
    delta = torch.randn(8, 16, 32)
    assert abs(concentration_isotropic(delta) - 1.0) < numerics["isotropic_concentration"]
    attn = torch.ones(16)
    dv = torch.randn(16, 8)
    assert abs(concentration_v(dv, attn) - 1.0) < numerics["isotropic_concentration"]


def test_nrmse_zero_on_identity() -> None:
    a = torch.randn(3, 4, 5)
    assert float(nrmse(a, a).max()) < 1e-6
