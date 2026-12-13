from __future__ import annotations

from pathlib import Path

import torch

from kvport.rope.base import apply_rotary, toy_cos_sin
from kvport.rope.roundtrip import roundtrip_stats, write_rope_roundtrip

pytestmark = __import__("pytest").mark.cpu


def test_write_rope_roundtrip_artifact(tmp_path: Path) -> None:
    d, t = 128, 64
    pos = torch.arange(t)
    cos, sin = toy_cos_sin(pos, d)
    k = torch.randn(1, 2, t, d)
    stats = roundtrip_stats(apply_rotary(k, cos, sin), cos, sin)
    path = tmp_path / "manifests/rope_roundtrip.json"
    write_rope_roundtrip(path, {"toy_cpu": stats})
    assert path.exists()
    assert stats["max_rel"] < 1e-5 or stats["max_abs"] < 1e-4
