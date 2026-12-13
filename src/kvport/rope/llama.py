"""Llama-3.1 rotary convention — llama3 frequency scaling must come from the checkpoint config."""

from __future__ import annotations

from typing import Any

from kvport.rope.base import RopeError

REQUIRED_KEYS = (
    "rope_type",
    "factor",
    "low_freq_factor",
    "high_freq_factor",
    "original_max_position_embeddings",
)


def assert_llama3_rope_scaling(
    expected: dict[str, Any], hf_rope_scaling: dict[str, Any] | None
) -> None:
    if hf_rope_scaling is None:
        raise RopeError("Llama-3.1 checkpoint reports no rope_scaling; expected llama3 scaling")
    for key in REQUIRED_KEYS:
        if key not in hf_rope_scaling:
            raise RopeError(f"Llama-3.1 rope_scaling missing key {key!r}")
        got, want = hf_rope_scaling[key], expected.get(key)
        if isinstance(want, float | int) and not isinstance(want, bool):
            if abs(float(got) - float(want)) > 1e-6:
                raise RopeError(f"Llama-3.1 rope_scaling[{key!r}]={got} != {want}")
        elif got != want:
            raise RopeError(f"Llama-3.1 rope_scaling[{key!r}]={got!r} != {want!r}")
    if hf_rope_scaling.get("rope_type") != "llama3":
        raise RopeError(
            f"Llama-3.1 rope_scaling rope_type={hf_rope_scaling.get('rope_type')!r} != 'llama3'"
        )
