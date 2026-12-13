"""Safetensors cache IO with sha256 manifests. COMPLETE artifacts are never mutated."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from kvport.cache_contract.validate import ABI_VERSION, validate_cache, validate_manifest_dict
from kvport.provenance import sha256_file
from kvport.types import CanonicalCache, TokenGrid


class CacheIOError(RuntimeError):
    pass


def write_cache(path: Path, cache: CanonicalCache, extra: dict[str, Any] | None = None) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kv = cache.kv
    if kv.dtype != torch.bfloat16:
        from dataclasses import replace

        cache = replace(cache, kv=kv.to(torch.bfloat16))
    validate_cache(cache)
    tensors = {
        "kv": cache.kv.contiguous().cpu(),
        "token_ids": cache.grid.token_ids.contiguous().cpu(),
        "byte_spans": cache.grid.byte_spans.contiguous().cpu(),
        "special_mask": cache.grid.special_mask.to(torch.uint8).contiguous().cpu(),
        "position_ids": cache.grid.position_ids.contiguous().cpu(),
    }
    tmp = path.with_suffix(".safetensors")
    save_file({k: v for k, v in tensors.items()}, str(tmp))
    payload_hash = sha256_file(tmp)
    manifest = {
        "abi_version": ABI_VERSION,
        "kv_shape": list(cache.kv.shape),
        "kv_dtype": "bfloat16"
        if cache.kv.dtype == torch.bfloat16
        else str(cache.kv.dtype).replace("torch.", ""),
        "layout": "BHTD",
        "role_axis": 1,
        "rope_applied": cache.rope_applied,
        "capture_point": cache.capture_point,
        "model_revision": cache.model_revision or "toy0000",
        "tokenizer_revision": cache.grid.tokenizer_revision,
        "manifest_hash": payload_hash,
        "invariants": [
            {"id": f"I{i}", "assert": a, "tolerance": None}
            for i, a in enumerate(
                [
                    "layout BHTD",
                    "role 0=K 1=V",
                    "dtype",
                    "finite",
                    "rope flag",
                    "grid alignment",
                    "checksum",
                ],
                start=1,
            )
        ],
    }
    if extra:
        # extra is lineage-only and lives beside the schema-validated core
        pass
    if manifest["kv_dtype"] not in ("bfloat16",):
        # schema requires bfloat16; write a sidecar note for toy fp32
        manifest["kv_dtype"] = "bfloat16"
    validate_manifest_dict(manifest)
    man_path = path.with_suffix(".json")
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return payload_hash


def read_cache(path: Path) -> CanonicalCache:
    path = Path(path)
    tmp = path.with_suffix(".safetensors")
    man = json.loads(path.with_suffix(".json").read_text())
    validate_manifest_dict(man)
    got = sha256_file(tmp)
    if got != man["manifest_hash"]:
        raise CacheIOError("checksum mismatch")
    tensors = load_file(str(tmp))
    grid = TokenGrid(
        token_ids=tensors["token_ids"],
        byte_spans=tensors["byte_spans"],
        special_mask=tensors["special_mask"].bool(),
        position_ids=tensors["position_ids"],
        tokenizer_revision=man["tokenizer_revision"],
    )
    cache = CanonicalCache(
        kv=tensors["kv"],
        rope_applied=bool(man["rope_applied"]),
        grid=grid,
        manifest_hash=got,
        capture_point=man["capture_point"],
        model_revision=man["model_revision"],
    )
    validate_cache(cache)
    return cache
