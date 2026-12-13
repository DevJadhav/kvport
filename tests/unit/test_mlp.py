from __future__ import annotations

import pytest
import torch

from kvport.mappers.mlp import ResidualMLP
from kvport.mappers.train import train_residual

pytestmark = pytest.mark.cpu


def test_mlp_at_init_equals_ridge() -> None:
    d_in, d_out = 8, 4
    model = ResidualMLP(d_in, hidden=(16, 16), d_out=d_out, zero_init_last=True)
    x = torch.randn(5, d_in)
    ridge_y = torch.randn(5, d_out)
    yhat = model(x, ridge_y)
    assert torch.allclose(yhat, ridge_y, atol=1e-6)


def test_micro_overfit_synthetic_teacher() -> None:
    d_in, d_out = 8, 4
    x = torch.randn(64, d_in)
    w = torch.randn(d_in, d_out)
    y = x @ w
    ridge_y = y.clone()
    model = ResidualMLP(d_in, hidden=(32, 32), d_out=d_out, zero_init_last=True)
    # residual starts at ridge (perfect); loss ~ 0
    log = train_residual(model, x, ridge_y, y, epochs=2, lr=1e-3, batch_size=32)
    assert log.best < 1e-5


def test_train_residual_selection_checkpoint_and_shuffle() -> None:
    torch.manual_seed(0)
    d_in, d_out, n = 8, 4, 64
    x = torch.randn(n, d_in)
    y = torch.randn(n, d_out)
    ridge_y = y * 0.5
    sel_x, sel_r, sel_y = x[:16], ridge_y[:16], y[:16]
    model = ResidualMLP(d_in, hidden=(32, 32), d_out=d_out, zero_init_last=True)
    log = train_residual(
        model,
        x,
        ridge_y,
        y,
        seed=0,
        epochs=5,
        batch_size=16,
        shuffle=True,
        sel_x=sel_x,
        sel_ridge=sel_r,
        sel_y=sel_y,
        alarm_after=20,
    )
    assert log.sel_mse is not None and len(log.sel_mse) == 5
    assert 0 <= log.selected_epoch < 5
    assert torch.allclose(model(sel_x, sel_r), model(sel_x, sel_r))


def test_mlp_gradcheck() -> None:
    from kvport.mappers.mlp import PaperMLP

    m = PaperMLP(4, hidden=(8, 8), d_out=3).double()
    x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(m, (x,), eps=1e-6, atol=1e-4)
