"""Paper-matched MLP and zero-init residual mapper."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class PaperMLP(nn.Module):
    def __init__(self, d_in: int, hidden: tuple[int, ...] = (1024, 1024), d_out: int = 128):
        super().__init__()
        layers: list[nn.Module] = []
        prev = d_in
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ResidualMLP(nn.Module):
    def __init__(
        self,
        d_in: int,
        hidden: tuple[int, ...] = (1024, 1024),
        d_out: int = 128,
        *,
        zero_init_last: bool = True,
        alpha: float = 1.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.body = PaperMLP(d_in + d_out, hidden, d_out)
        if zero_init_last:
            last = self.body.net[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, x: Tensor, ridge_y: Tensor) -> Tensor:
        delta = self.body(torch.cat([x, ridge_y], dim=-1))
        return ridge_y + self.alpha * delta
