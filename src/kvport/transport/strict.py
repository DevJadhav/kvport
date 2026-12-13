"""Strict-prefix ablation: i*(j) = max {i : b_i <= c_j} (lags one semantic unit)."""

from __future__ import annotations

import torch
from torch import Tensor

from kvport.transport.endpoint import _squeeze
from kvport.types import SparseOperator, Transport


def strict_prefix_indices(spans_s: Tensor, spans_t: Tensor) -> Tensor:
    s = _squeeze(spans_s)
    t = _squeeze(spans_t)
    valid = []
    for idx in range(s.shape[0]):
        a, b = int(s[idx, 0]), int(s[idx, 1])
        if a >= 0 and b >= 0:
            valid.append((idx, b))
    out = torch.full((t.shape[0],), -1, dtype=torch.int64)
    p = 0
    last = -1
    for j in range(t.shape[0]):
        c, _d = int(t[j, 0]), int(t[j, 1])
        if c < 0:
            continue
        while p < len(valid) and valid[p][1] <= c:
            last = valid[p][0]
            p += 1
        out[j] = last
    return out


class StrictPrefixTransport(Transport):
    mode = "strict_prefix"

    def build(self, spans_s: Tensor, spans_t: Tensor) -> SparseOperator:
        idx = strict_prefix_indices(spans_s, spans_t)
        t_t = idx.numel()
        t_s = _squeeze(spans_s).shape[0]
        keep = idx >= 0
        row = torch.arange(t_t, dtype=torch.int64)[keep]
        col = idx[keep]
        weight = torch.ones(row.numel(), dtype=torch.float32)
        empty = torch.arange(t_t, dtype=torch.int64)[~keep]
        return SparseOperator(
            row=row, col=col, weight=weight, shape=(t_t, t_s), mode=self.mode, empty_rows=empty
        )
