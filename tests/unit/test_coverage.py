"""Source-cache coverage of a receiver prefix (uncovered tail under endpoint transport)."""

from __future__ import annotations

import pytest
import torch

from kvport.data.cross_family import GranularityTokenizer
from kvport.transport.coverage import source_prefix_count, uncovered_tail
from kvport.transport.endpoint import endpoint_indices
from kvport.transport.utf8 import tokenize_with_hf

pytestmark = pytest.mark.cpu


def _spans(pairs: list[tuple[int, int]]) -> torch.Tensor:
    return torch.tensor(pairs, dtype=torch.int64)


def test_fully_covered_prefix_has_no_tail() -> None:
    s = _spans([(0, 3), (3, 8), (8, 10)])
    t = _spans([(0, 3), (3, 5), (5, 8), (8, 10)])
    out = uncovered_tail(s, t, past=4)
    assert out["n_uncovered"] == 0
    assert out["first_uncovered"] is None
    assert out["byte_gap"] == 0


def test_truncated_source_leaves_tail() -> None:
    # source stops at byte 6; receiver rows ending at 8 and 10 lie beyond it
    s = _spans([(0, 3), (3, 6)])
    t = _spans([(0, 3), (3, 6), (6, 8), (8, 10)])
    out = uncovered_tail(s, t, past=4)
    assert out["n_uncovered"] == 2
    assert out["first_uncovered"] == 2
    assert out["byte_gap"] == 4
    # those rows all repeat the final source token under endpoint transport
    assert endpoint_indices(s, t).tolist() == [0, 1, 1, 1]


def test_past_limits_the_rows_counted() -> None:
    s = _spans([(0, 3), (3, 6)])
    t = _spans([(0, 3), (3, 6), (6, 8), (8, 10)])
    assert uncovered_tail(s, t, past=2)["n_uncovered"] == 0
    assert uncovered_tail(s, t, past=3)["n_uncovered"] == 1


def test_special_rows_are_ignored() -> None:
    s = _spans([(0, 3), (3, 6)])
    t = _spans([(-1, -1), (0, 3), (3, 6), (6, 8)])
    out = uncovered_tail(s, t, past=4)
    assert out["n_uncovered"] == 1
    assert out["first_uncovered"] == 3


def test_source_prefix_count_keeps_specials_and_cuts_at_byte() -> None:
    s = _spans([(-1, -1), (0, 3), (3, 6), (6, 9)])
    assert source_prefix_count(s, 6) == 3
    assert source_prefix_count(s, 5) == 2
    assert source_prefix_count(s, 100) == 4


def test_same_token_crop_on_finer_source_grid_is_uncovered() -> None:
    """The capture geometry: both grids cropped to the same token count, source finer."""
    text = "abcdefghijklmnopqrstuvwxyz" * 4
    fine = tokenize_with_hf(GranularityTokenizer(width=1), text, "fine")
    coarse = tokenize_with_hf(GranularityTokenizer(width=2), text, "coarse")
    n = 20
    s = fine.byte_spans[0, :n]  # 20 one-byte tokens cover 20 bytes
    t = coarse.byte_spans[0, :n]  # 20 two-byte tokens cover 40 bytes
    out = uncovered_tail(s, t, past=n)
    assert out["n_uncovered"] == 10
    assert out["first_uncovered"] == 10
    # reversing the roles (coarse source) leaves nothing uncovered
    assert uncovered_tail(t, s, past=n)["n_uncovered"] == 0
