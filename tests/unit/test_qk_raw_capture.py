"""QK-norm ablation prerequisite: capture_raw_k must actually read k_norm's INPUT
(pre-QK-norm, pre-RoPE), not its output — checkable on CPU with a tiny fake model
whose self_attn shape mirrors Qwen3's (k_proj -> view heads -> k_norm -> transpose).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from kvport.model_io.base import (
    GeometryError,
    capture_raw_k,
    qk_norm_gamma_stats,
)

pytestmark = pytest.mark.cpu


class _FakeRMSNorm(nn.Module):
    def __init__(self, dim: int, init: float = 1.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((dim,), init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(-1, keepdim=True)
        return self.weight * x * torch.rsqrt(var + 1e-6)


class _FakeAttn(nn.Module):
    def __init__(self, heads: int, dim: int, *, with_k_norm: bool = True) -> None:
        super().__init__()
        self.heads, self.dim = heads, dim
        self.k_proj = nn.Linear(heads * dim, heads * dim, bias=False)
        if with_k_norm:
            self.k_norm = _FakeRMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        k_raw = self.k_proj(x).view(b, t, self.heads, self.dim)
        k = self.k_norm(k_raw) if hasattr(self, "k_norm") else k_raw
        return k.transpose(1, 2)  # [B, H, T, D] — mirrors Qwen3Attention.forward


class _FakeLayer(nn.Module):
    def __init__(self, heads: int, dim: int, *, with_k_norm: bool = True) -> None:
        super().__init__()
        self.self_attn = _FakeAttn(heads, dim, with_k_norm=with_k_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.self_attn(x)


class _FakeModel(nn.Module):
    def __init__(
        self, *, n_layers: int = 2, heads: int = 2, dim: int = 4, with_k_norm: bool = True
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, heads * dim)
        self.layers = nn.ModuleList(
            [_FakeLayer(heads, dim, with_k_norm=with_k_norm) for _ in range(n_layers)]
        )
        self.model = SimpleNamespace(layers=self.layers)

    def forward(self, ids: torch.Tensor, use_cache: bool = False) -> SimpleNamespace:
        x = self.embed(ids)
        for layer in self.layers:
            layer(x)
        return SimpleNamespace(logits=None)


def _seeded_model(**kwargs) -> _FakeModel:
    torch.manual_seed(0)
    model = _FakeModel(**kwargs)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.5)
    model.eval()
    return model


def test_capture_raw_k_reads_pre_norm_input() -> None:
    model = _seeded_model(n_layers=2, heads=2, dim=4)
    ids = torch.randint(0, 16, (1, 5))

    raw_k = capture_raw_k(model, ids)  # [L, H, T, D]
    assert raw_k.shape == (2, 2, 5, 4)

    with torch.no_grad():
        x = model.embed(ids)
        for i, layer in enumerate(model.layers):
            expected = layer.self_attn.k_proj(x).view(1, 5, 2, 4)  # [B,T,H,D] pre-norm
            got = raw_k[i].permute(1, 0, 2)  # [T,H,D]
            assert torch.allclose(got, expected[0], atol=1e-6)
            # and it must differ from the post-norm value the real cache would hold
            post_norm = layer.self_attn.k_norm(expected)[0]  # [T, H, D], same layout as got
            assert not torch.allclose(got, post_norm, atol=1e-4)


def test_capture_raw_k_requires_k_norm() -> None:
    model = _seeded_model(n_layers=1, heads=2, dim=4, with_k_norm=False)
    ids = torch.randint(0, 16, (1, 3))
    with pytest.raises(GeometryError):
        capture_raw_k(model, ids)


def test_capture_raw_k_rejects_batch_gt_1() -> None:
    model = _seeded_model(n_layers=1, heads=2, dim=4)
    ids = torch.randint(0, 16, (2, 3))
    with pytest.raises(GeometryError):
        capture_raw_k(model, ids)


def test_gamma_stats_uniform_scalar_has_zero_cv() -> None:
    model = _seeded_model(n_layers=1, heads=2, dim=4)
    with torch.no_grad():
        model.layers[0].self_attn.k_norm.weight.copy_(torch.full((4,), 2.0))
    stats = qk_norm_gamma_stats(model)
    assert len(stats) == 1
    assert stats[0]["cv"] == pytest.approx(0.0, abs=1e-6)
    assert stats[0]["mean_abs"] == pytest.approx(2.0, abs=1e-6)


def test_gamma_stats_nonuniform_has_positive_cv() -> None:
    model = _seeded_model(n_layers=1, heads=2, dim=4)
    with torch.no_grad():
        model.layers[0].self_attn.k_norm.weight.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    stats = qk_norm_gamma_stats(model)
    assert stats[0]["cv"] > 0.1
