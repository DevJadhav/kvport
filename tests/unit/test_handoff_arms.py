"""handoff-eval candidate caches: role splices for the K/V attribution and the BOS row."""

from __future__ import annotations

import pytest
import torch

from kvport.cloud.handoff_eval import build_arms

pytestmark = pytest.mark.cpu


def _kv(fill: float) -> torch.Tensor:
    return torch.full((3, 2, 1, 2, 5, 4), fill)  # [L, 2, B, H, T, D]


def test_k_only_and_v_only_swap_exactly_one_role() -> None:
    mapped, native = _kv(1.0), _kv(2.0)
    arms = build_arms(mapped, native)
    assert torch.equal(arms["k_only"][:, 0], mapped[:, 0])
    assert torch.equal(arms["k_only"][:, 1], native[:, 1])
    assert torch.equal(arms["v_only"][:, 0], native[:, 0])
    assert torch.equal(arms["v_only"][:, 1], mapped[:, 1])
    assert arms["kvport"] is mapped and arms["selfcache"] is native


def test_inputs_are_not_modified() -> None:
    mapped, native = _kv(1.0), _kv(2.0)
    build_arms(mapped, native, mapped_trunc=_kv(3.0), bos_row=True)
    assert torch.all(mapped == 1.0) and torch.all(native == 2.0)


def test_bos_native_replaces_row_zero_only() -> None:
    mapped, native = _kv(1.0), _kv(2.0)
    arms = build_arms(mapped, native, bos_row=True)
    assert torch.all(arms["bos_native"][..., 0, :] == 2.0)
    assert torch.all(arms["bos_native"][..., 1:, :] == 1.0)
    assert "bos_native" not in build_arms(mapped, native)


def test_trunc_arm_only_when_given() -> None:
    mapped, native, trunc = _kv(1.0), _kv(2.0), _kv(3.0)
    assert "kvport_trunc" not in build_arms(mapped, native)
    assert build_arms(mapped, native, mapped_trunc=trunc)["kvport_trunc"] is trunc
