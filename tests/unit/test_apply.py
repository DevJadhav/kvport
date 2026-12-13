from __future__ import annotations

import numpy as np
import pytest
import torch

from kvport.mappers.apply import apply_layer, apply_layer_kv, apply_layer_loop
from kvport.mappers.bundle import MapperBundle

pytestmark = pytest.mark.cpu


def test_mapper_apply_matches_reference_loop(numerics) -> None:
    rng = np.random.default_rng(0)
    d_in, d_out, h, t = 16, 8, 4, 12
    bundle = MapperBundle(k=1)
    for head in range(h):
        bundle.add(
            0,
            head,
            "K",
            rng.standard_normal((d_in, d_out)).astype(np.float32),
            rng.standard_normal(d_out).astype(np.float32),
        )
        bundle.add(
            0,
            head,
            "V",
            rng.standard_normal((d_in, d_out)).astype(np.float32),
            rng.standard_normal(d_out).astype(np.float32),
        )
    x = torch.randn(t, d_in)
    k, v = apply_layer(x, bundle, 0, n_heads=h)
    k_ref, v_ref = apply_layer_loop(x, bundle, 0, n_heads=h)
    denom = k_ref.float().abs().max().clamp_min(1e-8)
    rel = float((k.float() - k_ref.float()).abs().max() / denom)
    assert rel <= numerics["bf16"]["mapper_apply"]
    assert k.shape == (1, h, t, d_out)
    assert v.shape == v_ref.shape


def test_apply_layer_kv_feeds_each_map_its_own_features() -> None:
    """The K and V ridge maps are fit on different source features (gathered K vs V).
    apply_layer_kv must route x_k -> K map and x_v -> V map. Regression for the cross-family
    eval bug where both maps got the K gather and V came out garbage."""
    rng = np.random.default_rng(1)
    d_in, d_out, h, t = 16, 8, 3, 10
    bundle = MapperBundle(k=1)
    for head in range(h):
        bundle.add(
            0,
            head,
            "K",
            rng.standard_normal((d_in, d_out)).astype(np.float32),
            np.zeros(d_out, np.float32),
        )
        bundle.add(
            0,
            head,
            "V",
            rng.standard_normal((d_in, d_out)).astype(np.float32),
            np.zeros(d_out, np.float32),
        )
    x_k = torch.randn(t, d_in)
    x_v = torch.randn(t, d_in)

    k, v = apply_layer_kv(x_k, x_v, bundle, 0, n_heads=h)
    k_ref, _ = apply_layer(x_k, bundle, 0, n_heads=h)
    _, v_ref = apply_layer(x_v, bundle, 0, n_heads=h)
    assert torch.allclose(k, k_ref, atol=1e-5)
    assert torch.allclose(v, v_ref, atol=1e-5)

    # V must NOT match what the old (buggy) path produced: V map applied to x_k.
    _, v_bug = apply_layer(x_k, bundle, 0, n_heads=h)
    assert not torch.allclose(v, v_bug, atol=1e-3)
