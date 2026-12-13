from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvport.config import ROOT, load_model_config
from kvport.hf_access import hf_token
from kvport.model_io.base import load_hf
from kvport.rope.roundtrip import roundtrip_stats, write_rope_roundtrip

pytestmark = pytest.mark.gpu


def _need_real_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if not hf_token() and not (ROOT / "kvport-weights").exists():
        pytest.skip("HF_TOKEN or local weights required")


def test_load_hf_geometry_and_qwen_capture_point() -> None:
    _need_real_gpu()
    cfg = load_model_config("qwen3_8b_base")
    adapter = load_hf(cfg, device="cuda", assert_warm_s=90.0)
    assert adapter.loaded.cfg.capture_point == "post_qk_norm_post_rope"
    grid = adapter.tokenize("Qwen3 capture geometry check.")
    q_pos = torch.arange(min(8, grid.length))
    cache = adapter.capture(grid, q_positions=q_pos)
    assert cache.kv.dtype == torch.bfloat16
    assert cache.kv.ndim == 6
    assert cache.sampled_q is not None
    assert cache.sampled_q.shape[0] == cfg.expected_layers
    assert cache.sampled_q.shape[1] == cfg.expected_query_heads
    assert cache.sampled_q.shape[-1] == 128
    pos = grid.position_ids[0]
    cos, sin = adapter.rotary_cos_sin(pos)
    k = cache.kv[0, 0, 0].to(torch.float32)
    stats = roundtrip_stats(k, cos, sin)
    write_rope_roundtrip(ROOT / "artifacts/manifests/rope_roundtrip.json", {"qwen3_8b_base": stats})
    assert stats["max_rel"] <= 1e-5 or stats["max_abs"] < 1e-4


def test_extracted_key_roundtrip_llama(repo_root: Path) -> None:
    _need_real_gpu()
    cfg = load_model_config("llama31_8b")
    adapter = load_hf(cfg, device="cuda", assert_warm_s=90.0)
    grid = adapter.tokenize("Llama extracted-key round trip.")
    cache = adapter.capture(grid)
    k = cache.kv[0, 0, 0].to(torch.float32)
    cos, sin = adapter.rotary_cos_sin(grid.position_ids[0])
    stats = roundtrip_stats(k, cos, sin)
    path = repo_root / "artifacts/manifests/rope_roundtrip.json"
    existing = {}
    if path.exists():
        import json

        existing = json.loads(path.read_text())
    existing["llama31_8b"] = stats
    write_rope_roundtrip(path, existing)
    bos = adapter.capture(adapter.tokenize(""))
    from kvport.inject.bos import save_bos_fixture

    save_bos_fixture(
        repo_root / "tests/golden/bos/llama31_8b.pt",
        bos.kv,
        revision=cfg.revision,
    )
