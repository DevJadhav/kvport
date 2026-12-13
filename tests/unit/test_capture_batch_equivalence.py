"""Batch-1 vs batch-8 equivalence within numerics["bf16"]["batch_equivalence"].

Same prompt, replicated across the batch dimension: each batch row attends only to itself
(no cross-batch leakage), so captured K/V for any row should match the batch=1 capture of
the same content, independent of how many other rows share the batch.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from kvport.model_io.base import HuggingFaceAdapter, LoadedModel, PaddingError, ToyAdapter, row_grid
from kvport.types import TokenGrid

pytestmark = pytest.mark.cpu


def _repeat_batch(grid: TokenGrid, n: int) -> TokenGrid:
    return replace(
        grid,
        token_ids=grid.token_ids.repeat(n, 1),
        byte_spans=grid.byte_spans.repeat(n, 1, 1),
        special_mask=grid.special_mask.repeat(n, 1),
        position_ids=grid.position_ids.repeat(n, 1),
    )


def test_batch1_vs_batch8_kv_equivalence(numerics) -> None:
    adapter = ToyAdapter(seed=0)
    grid1 = adapter.tokenize("the quick brown fox jumps over the lazy dog")
    grid8 = _repeat_batch(grid1, 8)

    kv1 = adapter.capture(grid1).kv  # [L, 2, 1, H, T, D]
    kv8 = adapter.capture(grid8).kv  # [L, 2, 8, H, T, D]

    kv1_f = kv1.to(torch.float32)
    kv8_f = kv8.to(torch.float32)
    denom = kv1_f.abs().max().clamp_min(1e-8)
    for b in range(8):
        rel = (kv8_f[:, :, b] - kv1_f[:, :, 0]).abs().max() / denom
        assert float(rel) <= numerics["bf16"]["batch_equivalence"], f"batch row {b} diverges"


def test_row_grid_keeps_single_batch() -> None:
    adapter = ToyAdapter(seed=0)
    grid = _repeat_batch(adapter.tokenize("abcd"), 3)
    row = row_grid(grid, 1)
    assert tuple(row.token_ids.shape) == (1, grid.length)
    assert torch.equal(row.token_ids[0], grid.token_ids[1])


def test_hf_capture_serializes_batch_to_batch1_forwards(numerics) -> None:
    """B>1 must be B=1 forwards concatenated, not a batched GEMM."""

    class _Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(1))
            self.batch_sizes: list[int] = []

        def forward(self, ids, use_cache=True, output_hidden_states=False):
            del use_cache, output_hidden_states
            self.batch_sizes.append(int(ids.shape[0]))
            b, t = ids.shape
            base = torch.arange(b * 2 * t * 4, dtype=torch.float32).reshape(b, 2, t, 4)
            k = base + ids.float().unsqueeze(1).unsqueeze(-1)
            v = k + 1
            return SimpleNamespace(past_key_values=[(k, v)])

    cfg = SimpleNamespace(
        expected_layers=1,
        expected_query_heads=2,
        expected_head_dim=4,
        capture_point="post_rope",
        revision="abc1234",
    )
    model = _Model()
    adapter = HuggingFaceAdapter(
        LoadedModel(cfg=cfg, model=model, tokenizer=SimpleNamespace(pad_token_id=None))
    )
    ids = torch.arange(1, 7, dtype=torch.int64).unsqueeze(0)
    grid1 = TokenGrid(
        token_ids=ids,
        byte_spans=torch.zeros(1, 6, 2, dtype=torch.int64),
        special_mask=torch.zeros(1, 6, dtype=torch.bool),
        position_ids=torch.arange(6).unsqueeze(0),
        tokenizer_revision="abc1234",
    )
    kv1 = adapter.capture(grid1).kv.to(torch.float32)
    model.batch_sizes.clear()
    kv8 = adapter.capture(_repeat_batch(grid1, 8)).kv.to(torch.float32)
    assert model.batch_sizes == [1] * 8
    denom = kv1.abs().max().clamp_min(1e-8)
    for b in range(8):
        rel = float((kv8[:, :, b] - kv1[:, :, 0]).abs().max() / denom)
        assert rel <= numerics["bf16"]["batch_equivalence"]


def test_hf_capture_rejects_right_padding() -> None:
    class _Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(1))

        def forward(self, *args, **kwargs):
            raise AssertionError("padded batch must not reach forward")

    cfg = SimpleNamespace(
        expected_layers=1,
        expected_query_heads=2,
        expected_head_dim=4,
        capture_point="post_rope",
        revision="abc1234",
    )
    adapter = HuggingFaceAdapter(
        LoadedModel(cfg=cfg, model=_Model(), tokenizer=SimpleNamespace(pad_token_id=0))
    )
    ids = torch.tensor([[1, 2, 3, 0], [1, 2, 3, 0]], dtype=torch.int64)
    grid = TokenGrid(
        token_ids=ids,
        byte_spans=torch.zeros(2, 4, 2, dtype=torch.int64),
        special_mask=torch.zeros(2, 4, dtype=torch.bool),
        position_ids=torch.arange(4).unsqueeze(0).repeat(2, 1),
        tokenizer_revision="abc1234",
    )
    with pytest.raises(PaddingError):
        adapter.capture(grid)
