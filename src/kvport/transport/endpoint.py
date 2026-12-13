"""Endpoint-causal UTF-8 transport (default). Eq. 3.1: i*(j) = max {i : b_i <= d_j}."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from kvport.types import SparseOperator, Transport


def _squeeze(spans: Tensor) -> Tensor:
    spans = spans.to(dtype=torch.int64)
    if spans.ndim == 3:
        spans = spans[0]
    return spans


def endpoint_indices(spans_s: Tensor, spans_t: Tensor) -> Tensor:
    s = _squeeze(spans_s)
    t = _squeeze(spans_t)
    s_np = s.detach().cpu().numpy()
    t_np = t.detach().cpu().numpy()
    valid = (s_np[:, 0] >= 0) & (s_np[:, 1] >= 0)
    valid_idx = valid.nonzero()[0]
    valid_b = s_np[valid, 1]
    out_np = np.full((t_np.shape[0],), -1, dtype=np.int64)
    special = t_np[:, 0] < 0
    # two-pointer: last source whose right endpoint <= d_j (valid_b is monotone)
    p = 0
    last = -1
    n_valid = valid_b.shape[0]
    for j in range(t_np.shape[0]):
        if special[j]:
            continue
        d = int(t_np[j, 1])
        while p < n_valid and int(valid_b[p]) <= d:
            last = int(valid_idx[p])
            p += 1
        out_np[j] = last
    return torch.from_numpy(out_np)


class EndpointTransport(Transport):
    mode = "endpoint"

    def build(self, spans_s: Tensor, spans_t: Tensor) -> SparseOperator:
        idx = endpoint_indices(spans_s, spans_t)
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


def is_one_to_one(op: SparseOperator) -> bool:
    if op.row.numel() == 0:
        return True
    _, counts = torch.unique(op.row, return_counts=True)
    return bool(torch.all(counts == 1))
