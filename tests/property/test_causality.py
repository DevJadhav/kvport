from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from kvport.transport.endpoint import endpoint_indices

pytestmark = pytest.mark.cpu

N = 10_000


@settings(max_examples=N, deadline=None)
@given(st.lists(st.integers(1, 6), min_size=2, max_size=10))
def test_suffix_append_leaves_earlier_rows(lengths: list[int]) -> None:
    pairs = []
    a = 0
    for L in lengths:
        pairs.append((a, a + L))
        a += L
    s = torch.tensor(pairs, dtype=torch.int64)
    t = s.clone()
    idx = endpoint_indices(s, t)
    last = int(s[-1, 1])
    s2 = torch.cat([s, torch.tensor([[last, last + 3]])], dim=0)
    t2 = torch.cat([t, torch.tensor([[last, last + 3]])], dim=0)
    idx2 = endpoint_indices(s2, t2)
    assert idx2[: len(idx)].tolist() == idx.tolist()
