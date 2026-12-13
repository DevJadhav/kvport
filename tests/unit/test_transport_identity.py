from __future__ import annotations

import pytest

from kvport.transport.endpoint import EndpointTransport
from kvport.transport.utf8 import spans_from_char_offsets

pytestmark = pytest.mark.cpu


def test_identical_grids_are_identity() -> None:
    text = "abcdef"
    grid = spans_from_char_offsets(
        text,
        list(range(6)),
        [(i, i + 1) for i in range(6)],
        special_mask=[False] * 6,
    )
    spans = grid.byte_spans[0]
    op = EndpointTransport().build(spans, spans)
    idx = op.row_to_col()
    assert idx.tolist() == list(range(6))
