"""Gated Llama-3.1 access. Hard-stop if the pinned config cannot be fetched."""

from __future__ import annotations

import os
from typing import Any

from kvport.config import ModelConfig, load_model_config
from kvport.envfile import load_envfile
from kvport.model_io.base import GeometryError, assert_geometry


class LlamaAccessError(RuntimeError):
    pass


def hf_token() -> str | None:
    load_envfile()
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def fetch_config(cfg: ModelConfig, *, token: str | None = None) -> Any:
    from transformers import AutoConfig

    kwargs: dict[str, Any] = {"revision": cfg.revision}
    tok = token if token is not None else hf_token()
    if tok:
        kwargs["token"] = tok
    try:
        return AutoConfig.from_pretrained(cfg.repo_id, **kwargs)
    except Exception as exc:  # noqa: BLE001 — hard-stop with typed error
        raise LlamaAccessError(f"failed to fetch {cfg.repo_id}@{cfg.revision}: {exc}") from exc


def require_llama_config(*, token: str | None = None) -> Any:
    cfg = load_model_config("llama31_8b")
    tok = token if token is not None else hf_token()
    if not tok:
        raise LlamaAccessError("HF_TOKEN required for gated Llama-3.1 download")
    hf_cfg = fetch_config(cfg, token=tok)
    assert_geometry(cfg, hf_cfg)
    return hf_cfg


def live_autoconfig_matches_geometry(geometry: dict[str, Any]) -> None:
    """Live AutoConfig at each pinned sha vs artifacts/manifests/geometry.json."""
    from kvport.config import iter_model_configs

    cfgs = iter_model_configs()
    token = hf_token()
    required = {"qwen3_8b_base", "qwen3_8b", "qwen3_32b"}
    optional: set[str] = set()
    for name, row in geometry.items():
        if name not in cfgs:
            continue
        cfg = cfgs[name]
        if cfg.revision != row["revision"]:
            raise GeometryError(f"{name} revision {cfg.revision} != geometry {row['revision']}")
        gated = "llama" in cfg.repo_id.lower() or "mistral" in cfg.repo_id.lower()
        if gated and not token:
            continue
        try:
            hf_cfg = fetch_config(cfg, token=token)
            assert_geometry(cfg, hf_cfg)
        except LlamaAccessError:
            if name in required:
                raise
            continue
        except GeometryError:
            if name in optional:
                continue
            raise
