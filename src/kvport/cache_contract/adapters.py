"""Backend cache adapters (BHTD <-> HuggingFace past_key_values)."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from kvport.cache_contract.validate import ABIError, assert_layout_bhtd
from kvport.types import CanonicalCache


def joint_to_layer_pairs(kv: Tensor) -> list[tuple[Tensor, Tensor]]:
    """kv [L, 2, B, H, T, D] -> list of (K, V) each [B, H, T, D]."""
    if kv.ndim != 6 or kv.shape[1] != 2:
        raise ABIError("expected joint [L,2,B,H,T,D]")
    out = []
    for layer in range(kv.shape[0]):
        k = kv[layer, 0]
        v = kv[layer, 1]
        assert_layout_bhtd(k)
        out.append((k, v))
    return out


def layer_pairs_to_joint(pairs: list[tuple[Tensor, Tensor]]) -> Tensor:
    """Stack per-layer (K, V) to [L, 2, B, H, T, D]. Mixed devices go to CPU."""
    if not pairs:
        raise ABIError("empty layer pairs")
    devices = {k.device for k, _ in pairs} | {v.device for _, v in pairs}
    target = pairs[0][0].device if len(devices) == 1 else torch.device("cpu")
    ks = torch.stack([k.to(target) for k, _ in pairs], dim=0)
    vs = torch.stack([v.to(target) for _, v in pairs], dim=0)
    return torch.stack([ks, vs], dim=1)


def _clone_pairs(
    pairs: list[tuple[Tensor, Tensor]], *, device: torch.device | str | None = None
) -> tuple[tuple[Tensor, Tensor], ...]:
    out: list[tuple[Tensor, Tensor]] = []
    for key, value in pairs:
        key = key.contiguous()
        value = value.contiguous()
        if device is not None:
            key = key.to(device)
            value = value.to(device)
        out.append((key, value))
    return tuple(out)


def wrap_legacy_kv_as_cache(pairs: tuple[tuple[Tensor, Tensor], ...]) -> Any:
    """HF 4.51+ refuses raw tuples; wrap so get_seq_length() equals prefix T."""
    try:
        from transformers.cache_utils import DynamicCache
    except ImportError:
        return pairs
    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(pairs)
    cache = DynamicCache()
    for layer_idx, (key_states, value_states) in enumerate(pairs):
        cache.update(key_states, value_states, layer_idx)
    return cache


def to_past_key_values(
    cache: CanonicalCache,
    backend: str = "eager",
    *,
    device: torch.device | str | None = None,
) -> Any:
    del backend
    pairs = _clone_pairs(joint_to_layer_pairs(cache.kv), device=device)
    return wrap_legacy_kv_as_cache(pairs)


def decoder_layers(model: Any) -> list[Any] | None:
    """Locate the decoder ModuleList on a HF causal LM (device_map-aware)."""
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ):
        obj: Any = model
        ok = True
        for part in path:
            obj = getattr(obj, part, None)
            if obj is None:
                ok = False
                break
        if ok and hasattr(obj, "__len__") and len(obj) > 0:
            return list(obj)
    return None


def layer_devices(model: Any, n_layers: int) -> list[torch.device]:
    """Per-layer parameter device. device_map=auto splits 32B across GPUs."""
    layers = decoder_layers(model)
    if layers is None or len(layers) != n_layers:
        dev = next(model.parameters()).device
        return [dev] * n_layers
    out: list[torch.device] = []
    for layer in layers:
        try:
            out.append(next(layer.parameters()).device)
        except StopIteration:
            out.append(next(model.parameters()).device)
    return out


def to_past_key_values_for_model(cache: CanonicalCache, model: Any) -> Any:
    """Place each layer's KV on that layer's device (required for device_map=auto)."""
    n_layers = int(cache.kv.shape[0])
    devices = layer_devices(model, n_layers)
    pairs = joint_to_layer_pairs(cache.kv)
    placed: list[tuple[Tensor, Tensor]] = []
    for i, (key, value) in enumerate(pairs):
        dev = devices[i]
        placed.append((key.contiguous().to(dev), value.contiguous().to(dev)))
    return wrap_legacy_kv_as_cache(tuple(placed))
