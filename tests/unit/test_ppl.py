from __future__ import annotations

import pytest
import torch

from kvport.metrics.ppl import (
    native_equals_full_forward_rel,
    next_token_nll,
    prefix_ppl,
    prefix_suffix_nll,
)

pytestmark = pytest.mark.cpu


def test_prefix_ppl_native_equals_full_forward(numerics) -> None:
    t, v, prefix = 16, 8, 8
    ids = torch.arange(t) % v
    logits = torch.zeros(t, v)
    logits[torch.arange(t - 1), ids[1:]] = 10.0
    nll_full = next_token_nll(logits, ids)
    ppl_full = prefix_ppl(nll_full[prefix - 1 :])
    ppl_pref = prefix_ppl(prefix_suffix_nll(logits, ids, prefix_len=prefix))
    assert native_equals_full_forward_rel(ppl_pref, ppl_full) <= numerics["fp32"]["prefix_ppl_rel"]
