"""Llama-3.1 adapter — BOS is explicit and required; a missing BOS breaks cache alignment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kvport.config import ModelConfig


def assert_llama_bos(cfg: ModelConfig, tokenizer: Any) -> None:
    from kvport.model_io.base import assert_bos_matches

    if not cfg.adds_bos:
        raise ValueError(f"{cfg.repo_id}: Llama-3.1 configs must set adds_bos=True")
    assert_bos_matches(cfg, tokenizer)
