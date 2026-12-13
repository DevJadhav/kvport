from __future__ import annotations

import pytest
import torch

from kvport.inject.assemble import assemble_mapped
from kvport.types import TokenGrid

pytestmark = pytest.mark.cpu


def _grid(length: int) -> TokenGrid:
    return TokenGrid(
        token_ids=torch.arange(length).unsqueeze(0),
        byte_spans=torch.zeros(1, length, 2, dtype=torch.int64),
        special_mask=torch.zeros(1, length, dtype=torch.bool),
        position_ids=torch.arange(length).unsqueeze(0),
        tokenizer_revision="test",
    )


def test_assembled_cache_length_equals_receiver_prefix() -> None:
    m = 8
    prefix = m - 1
    l, b, h, d = 2, 1, 2, 4
    k = torch.randn(l, b, h, prefix, d)
    v = torch.randn(l, b, h, prefix, d)
    cos = torch.zeros(prefix, d)
    sin = torch.zeros(prefix, d)
    cache = assemble_mapped(
        k, v, _grid(prefix), cos, sin, model_revision="rev", rope_policy="strip_no_reapply"
    )
    assert cache.kv.shape[-2] == prefix
    assert cache.grid.length == prefix


def test_assembled_cache_passes_abi_with_bos() -> None:
    prefix = 7
    content = prefix - 1
    l, b, h, d = 2, 1, 2, 4
    k = torch.randn(l, b, h, content, d)
    v = torch.randn(l, b, h, content, d)
    bos = torch.randn(l, 2, b, h, 1, d)
    cos = torch.zeros(content, d)
    sin = torch.zeros(content, d)
    cache = assemble_mapped(
        k,
        v,
        _grid(content),
        cos,
        sin,
        model_revision="rev",
        bos_kv=bos,
        rope_policy="strip_no_reapply",
    )
    assert cache.kv.shape[-2] == prefix
    assert cache.grid.length == prefix
    assert bool(cache.grid.special_mask[0, 0])
