"""Model_io/{llama,qwen,ministral}.py assert real family conventions
(BOS presence, Ministral text-decoder-only) instead of being empty stubs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kvport.config import iter_model_configs
from kvport.model_io.base import GeometryError, assert_bos_matches
from kvport.model_io.llama import assert_llama_bos
from kvport.model_io.ministral import assert_ministral_bos, assert_ministral_text_only
from kvport.model_io.qwen import assert_qwen_bos

pytestmark = pytest.mark.cpu


class _FakeTokenizer:
    def __init__(self, *, bos_token_id: int | None, prepends_bos: bool):
        self.bos_token_id = bos_token_id
        self._prepends_bos = prepends_bos

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        ids = [7, 8, 9]
        if self._prepends_bos and add_special_tokens and self.bos_token_id is not None:
            ids = [self.bos_token_id, *ids]
        return {"input_ids": ids}


def test_assert_bos_matches_accepts_correct_convention() -> None:
    cfg = iter_model_configs()["llama31_8b"]
    assert_bos_matches(cfg, _FakeTokenizer(bos_token_id=128000, prepends_bos=True))

    cfg_no_bos = iter_model_configs()["qwen3_8b"]
    assert_bos_matches(cfg_no_bos, _FakeTokenizer(bos_token_id=None, prepends_bos=False))


def test_assert_bos_matches_rejects_mismatch() -> None:
    cfg = iter_model_configs()["llama31_8b"]  # adds_bos=True
    with pytest.raises(GeometryError):
        assert_bos_matches(cfg, _FakeTokenizer(bos_token_id=128000, prepends_bos=False))

    cfg_no_bos = iter_model_configs()["qwen3_8b"]  # adds_bos=False
    with pytest.raises(GeometryError):
        assert_bos_matches(cfg_no_bos, _FakeTokenizer(bos_token_id=1, prepends_bos=True))


def test_assert_llama_bos_requires_adds_bos_true() -> None:
    cfg = iter_model_configs()["llama31_8b"]
    assert_llama_bos(cfg, _FakeTokenizer(bos_token_id=128000, prepends_bos=True))


def test_assert_qwen_bos_requires_adds_bos_false() -> None:
    cfg = iter_model_configs()["qwen3_8b"]
    assert_qwen_bos(cfg, _FakeTokenizer(bos_token_id=None, prepends_bos=False))


def test_assert_ministral_bos_requires_adds_bos_true() -> None:
    cfg = iter_model_configs()["ministral3_8b"]
    assert_ministral_bos(cfg, _FakeTokenizer(bos_token_id=1, prepends_bos=True))


def test_assert_ministral_text_only_accepts_plain_model() -> None:
    cfg = iter_model_configs()["ministral3_8b"]
    plain_model = SimpleNamespace()
    assert_ministral_text_only(cfg, plain_model)


def test_assert_ministral_text_only_rejects_vision_components() -> None:
    cfg = iter_model_configs()["ministral3_8b"]
    multimodal_model = SimpleNamespace(vision_tower=object())
    with pytest.raises(GeometryError):
        assert_ministral_text_only(cfg, multimodal_model)


def test_assert_ministral_text_only_rejects_config_mismatch() -> None:
    cfg = iter_model_configs()["ministral3_8b"]
    bad_cfg = cfg.model_copy(update={"text_decoder_only": False})
    with pytest.raises(ValueError):
        assert_ministral_text_only(bad_cfg, SimpleNamespace())
