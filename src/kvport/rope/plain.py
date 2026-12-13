"""Plain (unscaled) RoPE convention: no rope_scaling dict expected. Used by Qwen3."""

from __future__ import annotations

from typing import Any

from kvport.rope.base import RopeError


def assert_plain_rope_scaling(family: str, hf_rope_scaling: dict[str, Any] | None) -> None:
    if hf_rope_scaling is None:
        return
    rope_type = str(hf_rope_scaling.get("rope_type") or hf_rope_scaling.get("type") or "default")
    # HuggingFace serializes unscaled RoPE as rope_type=default (optionally echoing rope_theta).
    extra = {
        k: v for k, v in hf_rope_scaling.items() if k not in {"rope_type", "type", "rope_theta"}
    }
    if rope_type in {"default", "none", ""} and not extra:
        return
    raise RopeError(
        f"{family} checkpoint reports rope_scaling={hf_rope_scaling!r}; "
        "expected None/default (plain RoPE)"
    )
