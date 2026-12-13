from __future__ import annotations

from dataclasses import replace

import pytest
import torch

pytestmark = pytest.mark.gpu


def test_batch_equivalence() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    from kvport.model_io.base import ToyAdapter

    a = ToyAdapter(seed=0)
    grid1 = a.tokenize("the quick brown fox jumps over the lazy dog")
    grid8 = replace(
        grid1,
        token_ids=grid1.token_ids.repeat(8, 1),
        byte_spans=grid1.byte_spans.repeat(8, 1, 1),
        special_mask=grid1.special_mask.repeat(8, 1),
        position_ids=grid1.position_ids.repeat(8, 1),
    )
    kv1 = a.capture(grid1).kv.to(torch.float32)
    kv8 = a.capture(grid8).kv.to(torch.float32)
    denom = kv1.abs().max().clamp_min(1e-8)
    for b in range(8):
        rel = (kv8[:, :, b] - kv1[:, :, 0]).abs().max() / denom
        assert float(rel) <= 2.0e-3, f"batch row {b} diverges"
