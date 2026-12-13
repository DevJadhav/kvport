"""Cache ABI validation against specs/cache_contract.schema.json."""

from __future__ import annotations

import json
from typing import Any

import jsonschema
import torch
from torch import Tensor

from kvport.config import SPECS
from kvport.types import CanonicalCache

SCHEMA_PATH = SPECS / "cache_contract.schema.json"
ABI_VERSION = "v0.1"


class ABIError(ValueError):
    pass


def load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text())


def validate_manifest_dict(doc: dict[str, Any]) -> None:
    jsonschema.validate(doc, load_schema())


def validate_cache(cache: CanonicalCache) -> None:
    kv = cache.kv
    if kv.ndim != 6:
        raise ABIError(f"joint cache must be 6D [L,2,B,H,T,D], got {tuple(kv.shape)}")
    _, role, _, _, t, _ = kv.shape
    if role != 2:
        raise ABIError("role axis must have size 2 (K, V)")
    if kv.dtype not in (torch.bfloat16, torch.float32):
        # tests may use fp32; production is bf16
        if kv.dtype != torch.float32:
            raise ABIError(f"unexpected dtype {kv.dtype}")
    if not torch.isfinite(kv.float()).all():
        raise ABIError("non-finite K/V")
    if cache.grid.length != t:
        raise ABIError("T does not match TokenGrid length")
    if cache.grid.byte_spans.shape[-2] != t:
        raise ABIError("span T mismatch")
    specials = cache.grid.special_mask
    spans = cache.grid.byte_spans
    if specials.any():
        bad = specials & ((spans[..., 0] >= 0) | (spans[..., 1] >= 0))
        if bad.any():
            raise ABIError("special tokens must have sentinel spans (-1, -1)")


def assert_layout_bhtd(k: Tensor) -> None:
    """Reject BTHD passed as BHTD: we require [B, H, T, D] with H typically 8 and D 128."""
    if k.ndim != 4:
        raise ABIError(f"expected BHTD 4D, got {k.ndim}D")
    b, h, t, d = k.shape
    if h > t and t <= 8 and h > 32:
        raise ABIError("possible BTHD passed as BHTD")
