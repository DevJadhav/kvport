"""Ministral-3 text-decoder rotary convention — YaRN scaling from the checkpoint config."""

from __future__ import annotations

from typing import Any

from kvport.rope.base import RopeError

REQUIRED_KEYS = ("rope_type", "factor", "original_max_position_embeddings")


def assert_ministral_rope_scaling(
    expected: dict[str, Any], hf_rope_scaling: dict[str, Any] | None
) -> None:
    if hf_rope_scaling is None:
        raise RopeError("Ministral-3 checkpoint reports no rope_scaling; expected yarn")
    rope_type = hf_rope_scaling.get("rope_type") or hf_rope_scaling.get("type")
    if str(rope_type).lower() != "yarn":
        raise RopeError(f"Ministral-3 rope_scaling rope_type={rope_type!r} != 'yarn'")
    for key in REQUIRED_KEYS:
        if key not in hf_rope_scaling and key != "rope_type":
            # rope_type may live under "type"
            if key == "rope_type":
                continue
            raise RopeError(f"Ministral-3 rope_scaling missing key {key!r}")
        want = expected.get(key)
        if want is None or key == "rope_type":
            continue
        if key not in hf_rope_scaling:
            raise RopeError(f"Ministral-3 rope_scaling missing key {key!r}")
        got = hf_rope_scaling[key]
        if isinstance(want, float | int) and not isinstance(want, bool):
            if abs(float(got) - float(want)) > 1e-6:
                raise RopeError(f"Ministral-3 rope_scaling[{key!r}]={got} != {want}")
        elif got != want:
            raise RopeError(f"Ministral-3 rope_scaling[{key!r}]={got!r} != {want!r}")
