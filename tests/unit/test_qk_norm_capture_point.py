"""Capture_point must actually match the model's QK-norm architecture.

Real-model confirmation (that Qwen3's HF forward genuinely captures K post-QK-norm, not
just that the module exists) needs GPU + real weights — deferred to item 7. This covers
the two parts checkable without a real model: the config-level invariant, and the
structural model check against a fake attention-layer tree.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from kvport.config import ModelConfig, iter_model_configs
from kvport.model_io.base import GeometryError, assert_qk_norm_capture_point

pytestmark = pytest.mark.cpu

BASE_KWARGS = dict(
    repo_id="org/model",
    revision="0123456789abcdef0123456789abcdef01234567",
    tokenizer_repo_id="org/model",
    tokenizer_revision="0123456789abcdef0123456789abcdef01234567",
    expected_layers=1,
    expected_kv_heads=1,
    expected_query_heads=1,
    expected_head_dim=8,
    expected_hidden_size=8,
    expected_rope_theta=10000.0,
    adds_bos=False,
)


def test_config_rejects_qk_norm_capture_point_mismatch() -> None:
    with pytest.raises(ValidationError):
        ModelConfig(**BASE_KWARGS, qk_norm=True, capture_point="post_rope")
    with pytest.raises(ValidationError):
        ModelConfig(**BASE_KWARGS, qk_norm=False, capture_point="post_qk_norm_post_rope")


def test_config_accepts_matching_capture_point() -> None:
    ModelConfig(**BASE_KWARGS, qk_norm=True, capture_point="post_qk_norm_post_rope")
    ModelConfig(**BASE_KWARGS, qk_norm=False, capture_point="post_rope")


def test_all_pinned_model_configs_satisfy_invariant() -> None:
    for cfg in iter_model_configs().values():
        expected = "post_qk_norm_post_rope" if cfg.qk_norm else "post_rope"
        assert cfg.capture_point == expected


def _fake_model(*, n_layers: int, with_qk_norm: bool) -> SimpleNamespace:
    def make_layer() -> SimpleNamespace:
        attn = SimpleNamespace()
        if with_qk_norm:
            attn.q_norm = object()
            attn.k_norm = object()
        return SimpleNamespace(self_attn=attn)

    return SimpleNamespace(model=SimpleNamespace(layers=[make_layer() for _ in range(n_layers)]))


def test_structural_check_passes_when_consistent() -> None:
    cfg = ModelConfig(**BASE_KWARGS, qk_norm=True, capture_point="post_qk_norm_post_rope")
    assert_qk_norm_capture_point(cfg, _fake_model(n_layers=2, with_qk_norm=True))

    cfg2 = ModelConfig(**BASE_KWARGS, qk_norm=False, capture_point="post_rope")
    assert_qk_norm_capture_point(cfg2, _fake_model(n_layers=2, with_qk_norm=False))


def test_structural_check_rejects_missing_qk_norm_modules() -> None:
    cfg = ModelConfig(**BASE_KWARGS, qk_norm=True, capture_point="post_qk_norm_post_rope")
    with pytest.raises(GeometryError):
        assert_qk_norm_capture_point(cfg, _fake_model(n_layers=2, with_qk_norm=False))


def test_structural_check_rejects_unexpected_qk_norm_modules() -> None:
    cfg = ModelConfig(**BASE_KWARGS, qk_norm=False, capture_point="post_rope")
    with pytest.raises(GeometryError):
        assert_qk_norm_capture_point(cfg, _fake_model(n_layers=2, with_qk_norm=True))
