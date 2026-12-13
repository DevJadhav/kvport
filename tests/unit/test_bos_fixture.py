"""Exact BOS fixture, spliced onto content via assemble_mapped/splice_bos.

A cache assembled from an independently-captured BOS row + content K/V must reproduce the
same values as a native single-forward capture of the whole sequence (the toy model is
deterministic, so this should match exactly, not just approximately).
"""

from __future__ import annotations

import torch

from kvport.inject.assemble import assemble_mapped
from kvport.model_io.base import ToyAdapter


def test_bos_fixture_splice_reproduces_native_capture() -> None:
    adapter = ToyAdapter(adds_bos=True, seed=0)
    text = "hello world"
    grid = adapter.tokenize(text)
    assert bool(grid.special_mask[0, 0]), "first token must be the BOS special"

    full_cache = adapter.capture(grid)  # native: one forward, BOS + content together

    bos_grid = adapter.tokenize("")  # BOS-only fixture
    bos_cache = adapter.capture(bos_grid)
    assert bos_cache.kv.shape[-2] == 1

    content_k = full_cache.kv[:, 0, :, :, 1:, :]
    content_v = full_cache.kv[:, 1, :, :, 1:, :]

    assembled = assemble_mapped(
        content_k,
        content_v,
        grid,  # the assembled cache spans the full sequence, BOS included
        cos=torch.empty(0),
        sin=torch.empty(0),
        model_revision=full_cache.model_revision,
        bos_kv=bos_cache.kv,
        rope_policy="strip_no_reapply",  # content already carries this model's own rope
    )

    assert assembled.kv.shape == full_cache.kv.shape
    # K/V projections are per-token and shouldn't depend on sequence length, but matmul isn't
    # guaranteed bit-identical across different input shapes; allow float32-epsilon-level noise.
    assert torch.allclose(assembled.kv, full_cache.kv, atol=1e-6, rtol=1e-6), (
        "BOS-spliced cache must match native capture"
    )
