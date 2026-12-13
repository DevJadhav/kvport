"""Revision-pinned BOS K/V fixture IO (Llama T=1 row)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from kvport.inject.cache_splice import splice_bos
from kvport.types import CanonicalCache


def save_bos_fixture(path: Path, kv: Tensor, *, revision: str) -> None:
    if kv.shape[-2] != 1:
        raise ValueError("BOS fixture must have T=1")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kv": kv.cpu(), "revision": revision}, path)


def load_bos_fixture(path: Path, *, revision: str) -> Tensor:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["revision"] != revision:
        raise ValueError(f"BOS fixture revision {payload['revision']} != {revision}")
    kv = payload["kv"]
    if kv.shape[-2] != 1:
        raise ValueError("BOS fixture must have T=1")
    return kv


def splice_loaded_bos(content: CanonicalCache, bos_kv: Tensor) -> CanonicalCache:
    from dataclasses import replace

    return replace(content, kv=splice_bos(content.kv, bos_kv))
