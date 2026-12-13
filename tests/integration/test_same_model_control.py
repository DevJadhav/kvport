from __future__ import annotations

import numpy as np
import pytest

from kvport.evaluation.same_model import recovery_meets_same_model
from kvport.mappers.ridge import RidgeStats, solve_ridge

pytestmark = pytest.mark.cpu


def test_same_model_control_recovery(numerics) -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 8))
    w = rng.standard_normal((8, 4))
    y = x @ w
    stats = RidgeStats.empty(8, 4)
    stats.add(x, y)
    sol = solve_ridge(stats, 1e-6, center=True)
    yhat = x @ sol.weight + sol.bias
    r2 = 1 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
    assert r2 >= numerics["same_model_r2_diagonal"]
    # Linear teacher: mapped NLL sits at ceiling.
    ll_floor = np.full(100, -10.0)
    ll_ceil = np.full(100, -2.0)
    ll_cand = ll_ceil.copy()
    rec = recovery_meets_same_model(ll_cand, ll_floor, ll_ceil, numerics)
    assert rec["pass"]
    assert rec["mean"] >= numerics["same_model_recovery"]
