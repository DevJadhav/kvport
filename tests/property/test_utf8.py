from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from kvport.transport.endpoint import endpoint_indices
from kvport.transport.strict import strict_prefix_indices
from kvport.transport.utf8 import (
    SpanError,
    assert_codepoint_boundary,
    concatenate_ordinary_bytes,
    spans_from_char_offsets,
    utf8_prefix_table,
)

pytestmark = pytest.mark.cpu

N = 10_000


@settings(max_examples=N, deadline=None)
@given(st.text(min_size=0, max_size=40))
def test_utf8_prefix_roundtrip(text: str) -> None:
    raw = text.encode("utf-8")
    table = utf8_prefix_table(text)
    acc = b""
    for i, _ch in enumerate(text):
        acc += raw[int(table[i]) : int(table[i + 1])]
    assert acc == raw


@settings(max_examples=N, deadline=None)
@given(st.text(min_size=0, max_size=40))
def test_concatenated_ordinary_spans_equal_utf8(text: str) -> None:
    if not text:
        return
    ids = list(range(len(text)))
    offsets = [(i, i + 1) for i in range(len(text))]
    grid = spans_from_char_offsets(text, ids, offsets, special_mask=[False] * len(text))
    assert concatenate_ordinary_bytes(text, grid) == text.encode("utf-8")


def test_mid_codepoint_byte_offset_raises() -> None:
    text = "é"  # U+00E9 → C3 A9
    with pytest.raises(SpanError, match="codepoint"):
        assert_codepoint_boundary(text, 1)


@settings(max_examples=N, deadline=None)
@given(st.lists(st.integers(min_value=1, max_value=5), min_size=1, max_size=12))
def test_causality_endpoint(lengths: list[int]) -> None:
    s_pairs = []
    t_pairs = []
    a = 0
    for L in lengths:
        s_pairs.append((a, a + L))
        a += L
    a = 0
    for L in reversed(lengths):
        t_pairs.append((a, a + L))
        a += L
    import torch

    s = torch.tensor(s_pairs, dtype=torch.int64)
    t = torch.tensor(t_pairs, dtype=torch.int64)
    idx = endpoint_indices(s, t)
    for j, i in enumerate(idx.tolist()):
        if i < 0:
            continue
        assert int(s[i, 1]) <= int(t[j, 1])
    idx_s = strict_prefix_indices(s, t)
    for j, i in enumerate(idx_s.tolist()):
        if i < 0:
            continue
        assert int(s[i, 1]) <= int(t[j, 0])
