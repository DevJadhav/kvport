"""Overlap-weighted mixture with endpoint eligibility. K replicates argmax; V averages."""

from __future__ import annotations

import torch
from torch import Tensor

from kvport.transport.endpoint import _squeeze
from kvport.types import SparseOperator, Transport


def overlap_weights(spans_s: Tensor, spans_t: Tensor) -> SparseOperator:
    s = _squeeze(spans_s)
    t = _squeeze(spans_t)
    rows: list[int] = []
    cols: list[int] = []
    weights: list[float] = []
    empty: list[int] = []
    for j in range(t.shape[0]):
        c, d = int(t[j, 0]), int(t[j, 1])
        if c < 0:
            empty.append(j)
            continue
        acc: list[tuple[int, float]] = []
        for i in range(s.shape[0]):
            a, b = int(s[i, 0]), int(s[i, 1])
            if a < 0 or b > d:
                continue
            inter = max(0, min(b, d) - max(a, c))
            if inter > 0:
                acc.append((i, float(inter)))
        total = sum(w for _, w in acc)
        if total <= 0:
            empty.append(j)
            continue
        for i, w in acc:
            rows.append(j)
            cols.append(i)
            weights.append(w / total)
    return SparseOperator(
        row=torch.tensor(rows, dtype=torch.int64),
        col=torch.tensor(cols, dtype=torch.int64),
        weight=torch.tensor(weights, dtype=torch.float32),
        shape=(t.shape[0], s.shape[0]),
        mode="overlap",
        empty_rows=torch.tensor(empty, dtype=torch.int64),
    )


class OverlapTransport(Transport):
    mode = "overlap"

    def build(self, spans_s: Tensor, spans_t: Tensor) -> SparseOperator:
        return overlap_weights(spans_s, spans_t)
