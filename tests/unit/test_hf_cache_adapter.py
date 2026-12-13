"""HF 4.51 requires a Cache object; prefix T must be visible as seq length."""

from __future__ import annotations

import torch

from kvport.cache_contract.adapters import to_past_key_values
from kvport.types import CanonicalCache, TokenGrid

pytestmark = __import__("pytest").mark.cpu


def _grid(length: int) -> TokenGrid:
    return TokenGrid(
        token_ids=torch.arange(length).unsqueeze(0),
        byte_spans=torch.zeros(1, length, 2, dtype=torch.int64),
        special_mask=torch.zeros(1, length, dtype=torch.bool),
        position_ids=torch.arange(length).unsqueeze(0),
        tokenizer_revision="test",
    )


def test_to_past_key_values_reports_prefix_length() -> None:
    t = 7
    cache = CanonicalCache(
        kv=torch.randn(3, 2, 1, 2, t, 4),
        rope_applied=True,
        grid=_grid(t),
        manifest_hash="",
    )
    pkv = to_past_key_values(cache)
    if hasattr(pkv, "get_seq_length"):
        assert int(pkv.get_seq_length()) == t
    else:
        assert pkv[0][0].shape[-2] == t
    from kvport.model_io.base import _layer_kv

    key, value = _layer_kv(pkv, 0)
    assert key.shape[-2] == t
    assert value.shape[-2] == t


def test_layer_pairs_to_joint_same_device() -> None:
    from kvport.cache_contract.adapters import layer_pairs_to_joint

    k = torch.randn(1, 2, 3, 4)
    v = torch.randn(1, 2, 3, 4)
    joint = layer_pairs_to_joint([(k, v), (k + 1, v + 1)])
    assert joint.shape == (2, 2, 1, 2, 3, 4)
    assert joint.device == k.device
