"""Sampled Q hooks. Structural implementation, verified on the toy model.

The real-model numeric check (hooked Qwen3/Llama q_proj output vs. a manual q_proj(hidden)
replication) needs GPU + real weights and is deferred to item 7.
"""

from __future__ import annotations

import torch

from kvport.model_io.base import ToyAdapter

pytestmark = __import__("pytest").mark.cpu


def test_q_hook_present_when_requested() -> None:
    adapter = ToyAdapter(seed=0)
    grid = adapter.tokenize("abcdefgh")
    q_pos = torch.tensor([0, 2, 5])
    cache = adapter.capture(grid, q_positions=q_pos)
    assert cache.sampled_q is not None
    l, h, n, d = cache.sampled_q.shape
    assert l == adapter.model.n_layers
    assert h == adapter.model.n_heads
    assert n == q_pos.numel()
    assert d == adapter.model.dim
    assert n <= 64
    assert cache.sampled_q.dtype == torch.bfloat16


def test_q_hook_absent_when_not_requested() -> None:
    adapter = ToyAdapter(seed=0)
    grid = adapter.tokenize("abcd")
    cache = adapter.capture(grid)
    assert cache.sampled_q is None


def test_q_hook_matches_manual_layer0_projection() -> None:
    """Layer 0's hooked Q has no prior-layer dependency: hidden state is just the embedding,
    so it can be independently recomputed as embed(ids) -> w_q[0](.) and compared exactly.

    Compares the hook's raw (pre-BF16-quantization) capture, not cache.sampled_q: a single
    BF16 cast of near-uniform-magnitude toy weights already carries ~0.2-0.4% quantization
    noise (see rope's bf16 round-trip finding), which would swamp this correctness check.
    The numerics["bf16"]["q_hook"] (1e-3) acceptance bound needs real model activation
    statistics to be meaningfully achievable — deferred to item 7.
    """
    adapter = ToyAdapter(seed=0)
    grid = adapter.tokenize("the quick brown fox")
    q_pos = torch.tensor([0, 1, 3])
    adapter.capture(grid, q_positions=q_pos)  # populates adapter.model.captured_q_raw

    with torch.no_grad():
        hidden0 = adapter.model.embed(grid.token_ids)
        manual_q0 = adapter.model.w_q[0](hidden0).index_select(dim=-2, index=q_pos)

    hooked_q0 = adapter.model.captured_q_raw[0].index_select(dim=-2, index=q_pos)
    assert torch.allclose(hooked_q0, manual_q0, atol=1e-6, rtol=1e-6)
