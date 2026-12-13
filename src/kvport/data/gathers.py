"""Stride-4 gather position manifests and live K/V gathers."""

from __future__ import annotations

import json
from typing import Any

import torch
from torch import Tensor

from kvport.provenance import sha256_bytes
from kvport.transport.controls import get_transport
from kvport.transport.gather import gather_kv
from kvport.types import CanonicalCache, SparseOperator


def stride4_positions(seq_len: int, stride: int = 4) -> list[int]:
    if seq_len < 0 or stride < 1:
        raise ValueError("seq_len >= 0 and stride >= 1")
    return list(range(0, seq_len, stride))


def gather_manifest(
    *,
    doc_id: str,
    direction: str,
    transport: str,
    seq_len: int,
    stride: int = 4,
) -> dict[str, Any]:
    positions = stride4_positions(seq_len, stride)
    body = {
        "doc_id": doc_id,
        "direction": direction,
        "transport": transport,
        "seq_len": seq_len,
        "stride": stride,
        "positions": positions,
    }
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"))
    body["sha256"] = sha256_bytes(payload.encode())
    return body


def positions_match_manifest(manifest: dict[str, Any]) -> bool:
    expected = stride4_positions(int(manifest["seq_len"]), int(manifest["stride"]))
    return list(manifest["positions"]) == expected


def none_operator(t_s: int, t_t: int) -> SparseOperator:
    """No-transport control: copy min(T_s, T_t) by index; remaining target rows empty."""
    n = min(int(t_s), int(t_t))
    row = torch.arange(n, dtype=torch.int64)
    col = torch.arange(n, dtype=torch.int64)
    empty = (
        torch.arange(n, t_t, dtype=torch.int64) if t_t > n else torch.zeros(0, dtype=torch.int64)
    )
    return SparseOperator(
        row=row,
        col=col,
        weight=torch.ones(n, dtype=torch.float32),
        shape=(t_t, t_s),
        mode="none",
        empty_rows=empty,
    )


def operator_for_caches(src: CanonicalCache, tgt: CanonicalCache, transport: str) -> SparseOperator:
    spans_s = src.grid.byte_spans
    spans_t = tgt.grid.byte_spans
    t_s = int(src.kv.shape[-2])
    t_t = int(tgt.kv.shape[-2])
    if transport == "none":
        return none_operator(t_s, t_t)
    op = get_transport(transport).build(spans_s, spans_t)
    return op


def gathered_kv(src: CanonicalCache, tgt: CanonicalCache, transport: str) -> tuple[Tensor, Tensor]:
    """Gather source K,V onto the target token axis. kv: [L,2,B,H,T,D]."""
    op = operator_for_caches(src, tgt, transport)
    keys = src.kv[:, 0]
    values = src.kv[:, 1]
    return gather_kv(keys, values, op)


def stride_rows(kv_role: Tensor, stride: int = 4) -> Tensor:
    """[L,B,H,T,D] → strided [T', L*H*D] in (layer, head, dim) order, B=0."""
    z = kv_role[:, 0, :, ::stride, :]
    t = z.shape[2]
    return z.permute(2, 0, 1, 3).reshape(t, -1)
