"""Ministral-3 text-decoder adapter — BOS required; must not carry vision components
(the base checkpoint we pin is text-decoder-only, not the multimodal variant)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kvport.config import ModelConfig

VISION_ATTRS = ("vision_tower", "multi_modal_projector", "vision_model")


def assert_ministral_bos(cfg: ModelConfig, tokenizer: Any) -> None:
    from kvport.model_io.base import assert_bos_matches

    if not cfg.adds_bos:
        raise ValueError(f"{cfg.repo_id}: Ministral-3 configs must set adds_bos=True")
    assert_bos_matches(cfg, tokenizer)


def assert_ministral_text_only(cfg: ModelConfig, model: Any) -> None:
    from kvport.model_io.base import GeometryError

    if not cfg.text_decoder_only:
        raise ValueError(f"{cfg.repo_id}: Ministral-3 configs must set text_decoder_only=True")
    for attr in VISION_ATTRS:
        if hasattr(model, attr):
            raise GeometryError(
                f"{cfg.repo_id}: model unexpectedly has {attr!r}; "
                "expected text-decoder-only checkpoint"
            )
