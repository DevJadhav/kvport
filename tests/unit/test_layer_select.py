from __future__ import annotations

import numpy as np
import pytest

from kvport.mappers.layer_select import (
    r2_matrix,
    refuse_test_split,
    selection_hash,
    top_k_grid,
    top_k_layers,
)
from kvport.mappers.ridge import LAMBDA_GRID, PAPER_BASELINE_LAMBDA, select_lambda

pytestmark = pytest.mark.cpu


def test_r2_matrix_shape_and_range(numerics) -> None:
    rng = np.random.default_rng(0)
    l_s, l_t, n, d = 3, 3, 20, 4
    y = rng.standard_normal((l_t, n, d))
    yhat = np.stack([y for _ in range(l_s)], axis=0)
    # off-diagonal: permute noise
    yhat = yhat.copy()
    yhat[0, 1] = rng.standard_normal((n, d))
    yhat[1, 0] = rng.standard_normal((n, d))
    r2 = r2_matrix(y, yhat, split="selection")
    assert r2.shape == (l_s, l_t)
    assert float(np.diag(r2).min()) >= numerics["same_model_r2_diagonal"]


def test_r2_refuses_test_split() -> None:
    with pytest.raises(ValueError, match="test"):
        refuse_test_split("test")
    with pytest.raises(ValueError, match="test"):
        r2_matrix(np.zeros((1, 2, 1)), np.zeros((1, 1, 2, 1)), split="test")


def test_top_k_same_model_picks_self_first() -> None:
    r2 = np.eye(4)
    r2[0, 0] = 1.0
    picked = top_k_layers(r2, 1)
    assert [row[0] for row in picked] == [0, 1, 2, 3]
    grid = top_k_grid(r2, ks=(1, 2, "all"))
    assert all(len(row) == 4 for row in grid["all"])
    assert selection_hash(picked) == selection_hash(top_k_layers(r2, 1))


def test_lambda_selection_uses_validation_only() -> None:
    assert PAPER_BASELINE_LAMBDA in LAMBDA_GRID
    with pytest.raises(ValueError, match="test"):
        select_lambda({0.01: 0.1}, split="test")
    chosen = select_lambda({0.0: 0.4, 0.01: 0.1, 0.1: 0.2}, split="dev")
    assert chosen == 0.01
