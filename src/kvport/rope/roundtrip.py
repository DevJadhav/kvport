"""Write RoPE round-trip measurements for extracted keys."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from torch import Tensor

from kvport.rope.base import apply_rotary, strip_rotary


def roundtrip_stats(keys: Tensor, cos: Tensor, sin: Tensor) -> dict[str, float]:
    """Extracted keys are already rotary; identity is apply(strip(k))."""
    rec = apply_rotary(strip_rotary(keys, cos, sin), cos, sin)
    diff = (rec - keys.to(rec.dtype)).abs()
    denom = keys.abs().to(rec.dtype).clamp_min(1e-8)
    rel = diff / denom
    return {
        "max_abs": float(diff.max()),
        "max_rel": float(rel.max()),
        "mean_rel": float(rel.mean()),
    }


def write_rope_roundtrip(path: Path, rows: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
