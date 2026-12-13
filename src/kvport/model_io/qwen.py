"""Qwen3 adapter — no BOS. QK-norm capture point is enforced separately by
assert_qk_norm_capture_point (structural, shared across families)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kvport.config import ModelConfig


def assert_qwen_bos(cfg: ModelConfig, tokenizer: Any) -> None:
    from kvport.model_io.base import assert_bos_matches

    if cfg.adds_bos:
        raise ValueError(f"{cfg.repo_id}: Qwen3 configs must set adds_bos=False")
    assert_bos_matches(cfg, tokenizer)
