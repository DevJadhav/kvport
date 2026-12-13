"""One-token bootstrap. Mapped prefix is 0..m-2; the receiver runs only u_{m-1}."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from kvport.types import CanonicalCache, FrozenModelAdapter


class BootstrapError(RuntimeError):
    pass


@dataclass
class BootstrapResult:
    logits: Tensor
    cache: CanonicalCache
    forward_count: int


def _forward_count_host(adapter: FrozenModelAdapter) -> object | None:
    """Prefer the adapter counter (HF); fall back to adapter.model (toy)."""
    if hasattr(adapter, "forward_count"):
        return adapter
    model = getattr(adapter, "model", None)
    if model is not None and hasattr(model, "forward_count"):
        return model
    return None


def bootstrap(
    adapter: FrozenModelAdapter, prefix: CanonicalCache, token_id: Tensor
) -> BootstrapResult:
    if prefix.kv.shape[-2] < 1:
        native = getattr(adapter, "native_prefill", None)
        if native is None:
            raise BootstrapError("empty prefix and adapter has no native_prefill fallback")
        host = _forward_count_host(adapter)
        if host is not None:
            host.forward_count = 0
        logits, cache = native(token_id)
        count = int(getattr(host, "forward_count", 1)) if host is not None else 1
        if count != 1:
            raise BootstrapError(f"native-prefill forward-count trace={count}, expected 1")
        if not torch.isfinite(logits.float()).all():
            raise BootstrapError("non-finite native-prefill logits")
        return BootstrapResult(logits=logits, cache=cache, forward_count=count)
    host = _forward_count_host(adapter)
    if host is not None:
        host.forward_count = 0
    logits, cache = adapter.bootstrap(prefix, token_id)
    count = int(getattr(host, "forward_count", 1)) if host is not None else 1
    if count != 1:
        raise BootstrapError(f"forward-count trace={count}, expected 1")
    if not torch.isfinite(logits.float()).all():
        raise BootstrapError("non-finite bootstrap logits")
    return BootstrapResult(logits=logits, cache=cache, forward_count=count)
