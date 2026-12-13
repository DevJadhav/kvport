"""Tokenizer-ignorant controls. Cannot become the default via omitted config."""

from __future__ import annotations

import warnings

import torch
from torch import Tensor

from kvport.transport.endpoint import EndpointTransport, _squeeze
from kvport.types import SparseOperator, Transport

DEFAULT_TRANSPORT = "endpoint"
CONTROL_MODES = frozenset({"index_aligned", "replicate", "overlap", "strict_prefix"})


class IndexAlignedTransport(Transport):
    mode = "index_aligned"

    def build(self, spans_s: Tensor, spans_t: Tensor) -> SparseOperator:
        warnings.warn(
            "index_aligned is a tokenizer-ignorant CONTROL, not the default", stacklevel=2
        )
        s = _squeeze(spans_s)
        t = _squeeze(spans_t)
        n = min(s.shape[0], t.shape[0])
        row = torch.arange(n, dtype=torch.int64)
        # skip specials on the target
        keep = t[:n, 0] >= 0
        row = row[keep]
        col = row.clone()
        empty = torch.arange(t.shape[0], dtype=torch.int64)
        used = torch.zeros(t.shape[0], dtype=torch.bool)
        used[row] = True
        empty = empty[~used]
        return SparseOperator(
            row=row,
            col=col,
            weight=torch.ones(row.numel(), dtype=torch.float32),
            shape=(t.shape[0], s.shape[0]),
            mode=self.mode,
            empty_rows=empty,
        )


class ReplicateTransport(Transport):
    mode = "replicate"

    def build(self, spans_s: Tensor, spans_t: Tensor) -> SparseOperator:
        warnings.warn("replicate is a CONTROL, not the default", stacklevel=2)
        s = _squeeze(spans_s)
        t = _squeeze(spans_t)
        row = torch.arange(t.shape[0], dtype=torch.int64)
        keep = t[:, 0] >= 0
        row = row[keep]
        col = torch.clamp(row, max=s.shape[0] - 1)
        empty = torch.arange(t.shape[0], dtype=torch.int64)[~keep]
        return SparseOperator(
            row=row,
            col=col,
            weight=torch.ones(row.numel(), dtype=torch.float32),
            shape=(t.shape[0], s.shape[0]),
            mode=self.mode,
            empty_rows=empty,
        )


def get_transport(mode: str | None) -> Transport:
    if mode is None:
        mode = DEFAULT_TRANSPORT
    table: dict[str, Transport] = {
        "endpoint": EndpointTransport(),
        "strict_prefix": __import__(
            "kvport.transport.strict", fromlist=["StrictPrefixTransport"]
        ).StrictPrefixTransport(),
        "overlap": __import__(
            "kvport.transport.overlap", fromlist=["OverlapTransport"]
        ).OverlapTransport(),
        "index_aligned": IndexAlignedTransport(),
        "replicate": ReplicateTransport(),
    }
    if mode not in table:
        raise ValueError(f"unknown transport {mode}")
    return table[mode]
