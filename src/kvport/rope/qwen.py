"""Qwen3 rotary convention: cos/sin from the checkpoint's own module (theta=1e6, no scaling)."""

from __future__ import annotations

from typing import Any

from kvport.rope.plain import assert_plain_rope_scaling


def assert_qwen3_rope_scaling(hf_rope_scaling: dict[str, Any] | None) -> None:
    assert_plain_rope_scaling("Qwen3", hf_rope_scaling)
