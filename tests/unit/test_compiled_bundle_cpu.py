"""The compiled (serving-path) mapper must match the offline endpoint map."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kvport.mappers.apply import apply_layer_kv
from kvport.mappers.bundle import MapperBundle
from kvport.mappers.compiled import compile_bundle, fast_map_kv
from kvport.mappers.features import build_x

pytestmark = pytest.mark.cpu

L_S, L_T, H, T, D, K = 3, 2, 2, 6, 4, 2
TOPK = [[0, 1], [1, 2]]
D_IN = K * H * D


def _toy_bundle() -> MapperBundle:
    rng = np.random.default_rng(0)
    b = MapperBundle(k=K, l_t=L_T, h_t=H, topk=TOPK)
    for t in range(L_T):
        for h in range(H):
            for role in ("K", "V"):
                b.add(
                    t,
                    h,
                    role,
                    rng.standard_normal((D_IN, D)).astype(np.float32),
                    rng.standard_normal(D).astype(np.float32),
                )
    return b


def _offline_map(tgt_kv: torch.Tensor, gk: torch.Tensor, gv: torch.Tensor, b: MapperBundle):
    mapped = tgt_kv.clone()
    for t in range(L_T):
        layers = TOPK[t]
        x_k = build_x([gk[s, 0] for s in layers], stride=1)
        x_v = build_x([gv[s, 0] for s in layers], stride=1)
        mk, mv = apply_layer_kv(x_k, x_v, b, t, n_heads=H)
        tm = min(int(mk.shape[-2]), int(mapped.shape[-2]))
        mapped[t, 0, 0, :, :tm] = mk[0, :, :tm]
        mapped[t, 1, 0, :, :tm] = mv[0, :, :tm]
    return mapped


def test_compile_bundle_shapes() -> None:
    cb = compile_bundle(_toy_bundle(), torch.device("cpu"), dtype=torch.float32)
    assert cb.wk.shape == (L_T, H, D_IN, D)
    assert cb.wk_flat.shape == (L_T, D_IN, H * D)  # heads side by side for one bmm
    assert cb.bk.shape == (L_T, H, D)
    assert cb.d_in == D_IN and cb.l_t == L_T and cb.h == H


def test_fast_map_matches_offline_endpoint_map() -> None:
    b = _toy_bundle()
    torch.manual_seed(1)
    gk = torch.randn(L_S, 1, H, T, D)
    gv = torch.randn(L_S, 1, H, T, D)
    tgt_kv = torch.randn(L_T, 2, 1, H, T, D)

    want = _offline_map(tgt_kv, gk, gv, b)
    cb = compile_bundle(b, torch.device("cpu"), dtype=torch.float32)
    got = fast_map_kv(tgt_kv, gk, gv, cb)

    assert got.shape == want.shape
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)
    # each role routed to its own features: V must differ from mapping V's weights
    # onto the K gather
    assert not torch.allclose(got[:, 1], tgt_kv[:, 1], atol=1e-3)
