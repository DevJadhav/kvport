from __future__ import annotations

import pytest
import torch

from kvport.inject.bootstrap import BootstrapError, bootstrap
from kvport.types import CanonicalCache, TokenGrid

pytestmark = pytest.mark.cpu


def _prefix() -> CanonicalCache:
    grid = TokenGrid(
        token_ids=torch.tensor([[1, 2]], dtype=torch.int64),
        byte_spans=torch.tensor([[[0, 1], [1, 2]]], dtype=torch.int64),
        special_mask=torch.zeros(1, 2, dtype=torch.bool),
        position_ids=torch.tensor([[0, 1]], dtype=torch.int64),
        tokenizer_revision="test",
    )
    kv = torch.zeros(2, 2, 1, 2, 2, 4)
    return CanonicalCache(kv=kv, rope_applied=True, grid=grid, manifest_hash="t")


class _HFStyleAdapter:
    """Mirrors HuggingFaceAdapter: counter on the adapter, no .model attribute."""

    def __init__(self, steps: int = 1) -> None:
        self.forward_count = 7
        self._steps = steps

    def bootstrap(self, prefix: CanonicalCache, token_id: torch.Tensor):
        self.forward_count += self._steps
        return torch.zeros(1, 1, 4), prefix


def test_hf_adapter_forward_count_is_enforced() -> None:
    prefix = _prefix()
    tok = torch.tensor([[3]], dtype=torch.int64)
    result = bootstrap(_HFStyleAdapter(), prefix, tok)
    assert result.forward_count == 1


def test_hf_adapter_rejects_extra_forwards() -> None:
    prefix = _prefix()
    tok = torch.tensor([[3]], dtype=torch.int64)
    with pytest.raises(BootstrapError, match="forward-count"):
        bootstrap(_HFStyleAdapter(steps=2), prefix, tok)
