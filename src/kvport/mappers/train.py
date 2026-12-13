"""Residual-MLP training loop on cached features. No LM gradients."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from kvport.determinism import set_determinism
from kvport.mappers.losses import mse_loss
from kvport.mappers.mlp import ResidualMLP


class EmaDeclineError(RuntimeError):
    pass


@dataclass
class TrainLog:
    losses: list[float]
    best: float
    seed: int
    ema: list[float]
    selected_epoch: int = 0
    sel_mse: list[float] | None = None


def train_residual(
    model: ResidualMLP,
    x: Tensor,
    ridge_y: Tensor,
    y: Tensor,
    *,
    seed: int = 0,
    lr: float = 1e-3,
    epochs: int = 20,
    batch_size: int = 4096,
    ema_beta: float = 0.9,
    alarm_after: int = 3,
    ema_floor: float = 1e-6,
    shuffle: bool = False,
    sel_x: Tensor | None = None,
    sel_ridge: Tensor | None = None,
    sel_y: Tensor | None = None,
) -> TrainLog:
    set_determinism(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x.shape[0]
    losses: list[float] = []
    emas: list[float] = []
    sel_mses: list[float] = []
    best = float("inf")
    best_sel = float("inf")
    best_state: dict[str, Tensor] | None = None
    selected_epoch = 0
    ema = 0.0
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    for epoch in range(epochs):
        epoch_loss = 0.0
        steps = 0
        if shuffle:
            order = torch.randperm(n, generator=gen)
            x_e, r_e, y_e = x[order], ridge_y[order], y[order]
        else:
            x_e, r_e, y_e = x, ridge_y, y
        for i in range(0, n, batch_size):
            xb, rb, yb = x_e[i : i + batch_size], r_e[i : i + batch_size], y_e[i : i + batch_size]
            yhat = model(xb, rb)
            loss = mse_loss(yhat, yb)
            if not torch.isfinite(loss):
                raise RuntimeError("NaN/Inf loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.detach())
            steps += 1
        mean = epoch_loss / max(steps, 1)
        losses.append(mean)
        best = min(best, mean)
        ema = mean if epoch == 0 else ema_beta * ema + (1.0 - ema_beta) * mean
        emas.append(ema)
        if epoch + 1 >= alarm_after and ema > ema_floor and emas[-1] >= emas[0] * (1.0 - 1e-12):
            raise EmaDeclineError(f"EMA-smoothed loss did not decline by epoch {epoch + 1}: {emas}")
        if sel_x is not None and sel_ridge is not None and sel_y is not None:
            with torch.no_grad():
                sm = float(((model(sel_x, sel_ridge).double() - sel_y.double()) ** 2).mean())
            sel_mses.append(sm)
            if sm < best_sel:
                best_sel = sm
                selected_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainLog(
        losses=losses,
        best=best,
        seed=seed,
        ema=emas,
        selected_epoch=selected_epoch,
        sel_mse=sel_mses or None,
    )
