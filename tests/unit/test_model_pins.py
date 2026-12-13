"""Model configs pin commit shas and expected geometry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from kvport.config import iter_model_configs, load_model_config

pytestmark = pytest.mark.cpu

GEOMETRY = {
    "qwen3_8b_base": dict(
        layers=36, kv=8, dim=128, theta=1_000_000.0, qk_norm=True, adds_bos=False
    ),
    "qwen3_8b": dict(layers=36, kv=8, dim=128, theta=1_000_000.0, qk_norm=True, adds_bos=False),
    "qwen3_32b": dict(layers=64, kv=8, dim=128, theta=1_000_000.0, qk_norm=True, adds_bos=False),
    "llama31_8b": dict(layers=32, kv=8, dim=128, theta=500_000.0, qk_norm=False, adds_bos=True),
    "ministral3_8b": dict(
        layers=34, kv=8, dim=128, theta=1_000_000.0, qk_norm=False, adds_bos=True
    ),
}


def test_model_config_matches_pinned() -> None:
    cfgs = iter_model_configs()
    assert set(GEOMETRY) <= set(cfgs)
    for name, want in GEOMETRY.items():
        cfg = cfgs[name]
        assert cfg.revision.lower() != "main"
        assert cfg.tokenizer_revision.lower() != "main"
        assert len(cfg.revision) >= 7
        assert cfg.expected_layers == want["layers"]
        assert cfg.expected_kv_heads == want["kv"]
        assert cfg.expected_head_dim == want["dim"]
        assert cfg.expected_rope_theta == want["theta"]
        assert cfg.qk_norm is want["qk_norm"]
        assert cfg.adds_bos is want["adds_bos"]
    llama = cfgs["llama31_8b"]
    assert llama.rope_scaling is not None
    assert llama.rope_scaling.get("rope_type") == "llama3"
    mini = cfgs["ministral3_8b"]
    assert mini.rope_scaling is not None
    assert mini.rope_scaling.get("rope_type") == "yarn"
    assert mini.expected_layers == 34


def test_model_config_rejects_main(tmp_path: Path) -> None:
    from pydantic import ValidationError

    raw = yaml.safe_load((Path("configs/model/llama31_8b.yaml")).read_text())
    raw["revision"] = "main"
    with pytest.raises(ValidationError):
        load_model_config.__wrapped__ if False else __import__(
            "kvport.config", fromlist=["ModelConfig"]
        ).ModelConfig.model_validate(raw)


def test_geometry_json_written(repo_root: Path) -> None:
    path = repo_root / "artifacts" / "manifests" / "geometry.json"
    assert path.exists()
    geo = json.loads(path.read_text())
    assert geo["qwen3_8b_base"]["expected_kv_heads"] == 8
