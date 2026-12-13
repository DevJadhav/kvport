"""Bootstrap() falls back to an ordinary one-token forward when the
prefix cache is empty, instead of raising an error promising unbuilt functionality."""

from __future__ import annotations

import pytest
import torch

from kvport.inject.bootstrap import BootstrapError, bootstrap
from kvport.model_io.base import ToyAdapter
from kvport.types import CanonicalCache, TokenGrid

pytestmark = pytest.mark.cpu


def _empty_prefix(tokenizer_revision: str) -> CanonicalCache:
    grid = TokenGrid(
        token_ids=torch.zeros(1, 0, dtype=torch.int64),
        byte_spans=torch.zeros(1, 0, 2, dtype=torch.int64),
        special_mask=torch.zeros(1, 0, dtype=torch.bool),
        position_ids=torch.zeros(1, 0, dtype=torch.int64),
        tokenizer_revision=tokenizer_revision,
    )
    kv = torch.zeros(2, 2, 1, 2, 0, 4)
    return CanonicalCache(kv=kv, rope_applied=True, grid=grid, manifest_hash="empty")


def test_empty_prefix_uses_native_fallback() -> None:
    adapter = ToyAdapter(seed=0)
    empty = _empty_prefix(adapter.cfg_revision)
    token = torch.tensor([[5]])

    result = bootstrap(adapter, empty, token)

    assert result.forward_count == 1
    assert result.cache.kv.shape[-2] == 1
    assert torch.isfinite(result.logits.float()).all()


def test_empty_prefix_fallback_matches_direct_native_prefill() -> None:
    adapter = ToyAdapter(seed=0)
    empty = _empty_prefix(adapter.cfg_revision)
    token = torch.tensor([[5]])

    via_bootstrap = bootstrap(adapter, empty, token)
    logits_direct, cache_direct = adapter.native_prefill(token)

    assert torch.allclose(via_bootstrap.logits, logits_direct)
    assert torch.allclose(via_bootstrap.cache.kv, cache_direct.kv)


def test_adapter_without_native_prefill_still_raises() -> None:
    class _NoFallbackAdapter:
        forward_count = 0

        def bootstrap(self, prefix, token_id):
            raise AssertionError("should not be called for an empty prefix")

    empty = _empty_prefix("x")
    with pytest.raises(BootstrapError, match="native_prefill"):
        bootstrap(_NoFallbackAdapter(), empty, torch.tensor([[1]]))
