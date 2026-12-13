"""Source-cache coverage of a receiver prefix under endpoint transport.

Endpoint transport gives receiver row ``j`` the last source token whose right byte
endpoint is ``<= d_j``. When the source cache stops before the receiver prefix does
(e.g. both grids cropped to the same *token* count while the source tokenizer emits
more tokens per byte), every later receiver row repeats the final source token. Those
rows are "uncovered": they carry K/V of text that ends before the row's own text.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from torch import Tensor


def _np_spans(spans: Tensor | np.ndarray) -> np.ndarray:
    arr = spans.detach().cpu().numpy() if isinstance(spans, Tensor) else np.asarray(spans)
    return arr.reshape(-1, 2).astype(np.int64)


def source_prefix_count(spans: Tensor | np.ndarray, cut_byte: int) -> int:
    """Number of leading source tokens whose right byte endpoint is <= cut_byte
    (special tokens carry sentinel spans and are kept)."""
    sp = _np_spans(spans)
    keep = (sp[:, 0] < 0) | (sp[:, 1] <= cut_byte)
    bad = np.flatnonzero(~keep)
    return int(bad[0]) if bad.size else int(sp.shape[0])


def uncovered_tail(
    spans_s: Tensor | np.ndarray, spans_t: Tensor | np.ndarray, past: int
) -> dict[str, Any]:
    """Receiver rows ``< past`` whose text ends after the source cache does.

    ``n_uncovered`` counts content rows with ``d_j > max_i b_i``; ``first_uncovered`` is
    the first such row (None if the prefix is fully covered); ``byte_gap`` is how far the
    last cached receiver row extends past the source (0 if covered).
    """
    s = _np_spans(spans_s)
    t = _np_spans(spans_t)[: max(int(past), 0)]
    s_ok = s[:, 0] >= 0
    t_ok = t[:, 0] >= 0
    last_s = int(s[s_ok, 1].max()) if s_ok.any() else -1
    last_t = int(t[t_ok, 1].max()) if t_ok.any() else -1
    beyond = np.flatnonzero(t_ok & (t[:, 1] > last_s))
    return {
        "n_uncovered": int(beyond.size),
        "first_uncovered": int(beyond[0]) if beyond.size else None,
        "last_source_byte": last_s,
        "last_receiver_byte": last_t,
        "byte_gap": max(last_t - last_s, 0),
    }


__all__ = ["source_prefix_count", "uncovered_tail"]
