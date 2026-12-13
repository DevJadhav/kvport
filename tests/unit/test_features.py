from __future__ import annotations

import pytest
import torch

from kvport.mappers.features import build_x, layout_hash, layout_hash_from_head_order

pytestmark = pytest.mark.cpu


def test_x_shape_and_column_order() -> None:
    a = layout_hash(("layer", "head", "dim"), k=8, h=8, d=128)
    b = layout_hash(("head", "layer", "dim"), k=8, h=8, d=128)
    assert a != b
    assert a == layout_hash(("layer", "head", "dim"), k=8, h=8, d=128)
    layers = [torch.randn(8, 16, 4) for _ in range(2)]
    x = build_x(layers, stride=4)
    assert x.shape == (4, 2 * 8 * 4)
    h1 = layout_hash_from_head_order(tuple(range(8)), k=2, d=4)
    h2 = layout_hash_from_head_order(tuple(reversed(range(8))), k=2, d=4)
    assert h1 != h2
    x_perm = build_x(layers, stride=4, head_order=tuple(reversed(range(8))))
    assert not torch.allclose(x, x_perm)
