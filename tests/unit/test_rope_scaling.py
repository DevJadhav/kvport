"""Rope_scaling is asserted at load time, per family — no silent substitution."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kvport.config import iter_model_configs
from kvport.model_io.base import GeometryError, assert_geometry
from kvport.rope.base import RopeError
from kvport.rope.llama import assert_llama3_rope_scaling
from kvport.rope.ministral import assert_ministral_rope_scaling
from kvport.rope.qwen import assert_qwen3_rope_scaling

pytestmark = pytest.mark.cpu


def _fake_hf_config(cfg, *, rope_scaling):
    return SimpleNamespace(
        num_hidden_layers=cfg.expected_layers,
        num_key_value_heads=cfg.expected_kv_heads,
        num_attention_heads=cfg.expected_query_heads,
        hidden_size=cfg.expected_hidden_size,
        rope_theta=cfg.expected_rope_theta,
        head_dim=cfg.expected_head_dim,
        rope_scaling=rope_scaling,
    )


def test_llama_geometry_accepts_matching_scaling() -> None:
    cfg = iter_model_configs()["llama31_8b"]
    hf_cfg = _fake_hf_config(cfg, rope_scaling=dict(cfg.rope_scaling))
    assert_geometry(cfg, hf_cfg)


def test_llama_geometry_rejects_missing_scaling() -> None:
    cfg = iter_model_configs()["llama31_8b"]
    hf_cfg = _fake_hf_config(cfg, rope_scaling=None)
    with pytest.raises(GeometryError):
        assert_geometry(cfg, hf_cfg)


def test_llama_geometry_rejects_wrong_factor() -> None:
    cfg = iter_model_configs()["llama31_8b"]
    bad = dict(cfg.rope_scaling)
    bad["factor"] = 4.0
    hf_cfg = _fake_hf_config(cfg, rope_scaling=bad)
    with pytest.raises(GeometryError):
        assert_geometry(cfg, hf_cfg)


def test_qwen_geometry_accepts_no_scaling() -> None:
    cfg = iter_model_configs()["qwen3_8b"]
    hf_cfg = _fake_hf_config(cfg, rope_scaling=None)
    assert_geometry(cfg, hf_cfg)


def test_qwen_geometry_rejects_unexpected_scaling() -> None:
    cfg = iter_model_configs()["qwen3_8b"]
    hf_cfg = _fake_hf_config(cfg, rope_scaling={"rope_type": "linear", "factor": 2.0})
    with pytest.raises(GeometryError):
        assert_geometry(cfg, hf_cfg)


def test_ministral_geometry_accepts_yarn() -> None:
    cfg = iter_model_configs()["ministral3_8b"]
    hf_cfg = _fake_hf_config(cfg, rope_scaling=dict(cfg.rope_scaling))
    assert_geometry(cfg, hf_cfg)


def test_ministral_geometry_rejects_missing_scaling() -> None:
    cfg = iter_model_configs()["ministral3_8b"]
    hf_cfg = _fake_hf_config(cfg, rope_scaling=None)
    with pytest.raises(GeometryError):
        assert_geometry(cfg, hf_cfg)


def test_assert_llama3_rope_scaling_direct() -> None:
    expected = {
        "rope_type": "llama3",
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192,
    }
    assert_llama3_rope_scaling(expected, dict(expected))
    with pytest.raises(RopeError):
        assert_llama3_rope_scaling(expected, None)
    with pytest.raises(RopeError):
        assert_llama3_rope_scaling(expected, {**expected, "rope_type": "linear"})


def test_assert_plain_rope_scaling_direct() -> None:
    assert_qwen3_rope_scaling(None)
    assert_qwen3_rope_scaling({"rope_type": "default", "rope_theta": 1_000_000})
    with pytest.raises(RopeError):
        assert_qwen3_rope_scaling({"rope_type": "linear"})
    assert_ministral_rope_scaling(
        {"rope_type": "yarn", "factor": 16.0, "original_max_position_embeddings": 16384},
        {
            "rope_type": "yarn",
            "factor": 16.0,
            "original_max_position_embeddings": 16384,
        },
    )
    with pytest.raises(RopeError):
        assert_ministral_rope_scaling({"rope_type": "yarn", "factor": 16.0}, None)
    with pytest.raises(RopeError):
        assert_ministral_rope_scaling(
            {"rope_type": "yarn", "factor": 16.0, "original_max_position_embeddings": 16384},
            {"rope_type": "linear"},
        )
