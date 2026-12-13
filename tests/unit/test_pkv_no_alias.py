"""One joint KV tensor may back many HF caches: decoding must never write into it."""

from __future__ import annotations

import pytest
import torch

from kvport.cloud.handoff_eval import _pkv

pytestmark = pytest.mark.cpu


def test_cache_growth_leaves_the_source_tensor_untouched() -> None:
    kv = torch.randn(2, 2, 1, 2, 5, 4)  # [L, 2, B, H, T, D]
    before = kv.clone()
    model = torch.nn.Linear(1, 1)  # only its parameter device is read
    pkv = _pkv(kv, model)
    for layer in range(kv.shape[0]):  # what a decode step does: append one position
        pkv.update(torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4), layer)
    assert torch.equal(kv, before)
    assert pkv.get_seq_length() == 6
    # a second cache over the same tensor still starts at the original length
    assert _pkv(kv, model).get_seq_length() == 5
