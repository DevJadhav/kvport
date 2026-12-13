from __future__ import annotations

import pytest
import torch

from kvport.inject.bootstrap import bootstrap
from kvport.model_io.base import ToyAdapter

pytestmark = pytest.mark.cpu


def test_prefix_cache_plus_last_token_matches_full_prefill() -> None:
    adapter = ToyAdapter(adds_bos=False, seed=0)
    text = "hello world"
    grid = adapter.tokenize(text)
    assert grid.length >= 2
    adapter.capture(grid)
    prefix_ids = grid.token_ids[:, :-1]
    last = grid.token_ids[:, -1]
    from kvport.types import TokenGrid

    prefix_grid = TokenGrid(
        token_ids=prefix_ids,
        byte_spans=grid.byte_spans[:, :-1],
        special_mask=grid.special_mask[:, :-1],
        position_ids=grid.position_ids[:, :-1],
        tokenizer_revision=grid.tokenizer_revision,
    )
    prefix_cache = adapter.capture(prefix_grid)
    result = bootstrap(adapter, prefix_cache, last)
    assert result.forward_count == 1
    full_logits = adapter.model(grid.token_ids).logits[0, -1]
    boot_logits = result.logits[0, -1]
    assert torch.isfinite(boot_logits).all()
    # toy path is exact if rotary positions match
    err = (full_logits - boot_logits).abs().max()
    assert float(err) < 1e-3
