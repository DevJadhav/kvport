"""Internal fidelity: nRMSE, cosine, attention-output cosine, K/V concentration (Eq. 3.15)."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from kvport.mappers.losses import attn_output_cosine


def cosine(a: Tensor, b: Tensor) -> Tensor:
    return F.cosine_similarity(a.flatten(1).float(), b.flatten(1).float(), dim=-1)


def nrmse(a: Tensor, b: Tensor) -> Tensor:
    err = (a.float() - b.float()).reshape(a.shape[0], -1)
    denom = b.float().reshape(b.shape[0], -1).norm(dim=-1).clamp_min(1e-8)
    return err.norm(dim=-1) / denom


def native_attn_cosine(q: Tensor, k: Tensor, v: Tensor) -> float:
    """1 - attn_output_cosine(q, k, v, k, v); native cache must be ≥ 0.999."""
    return float(1.0 - attn_output_cosine(q, k, v, k, v))


def concentration_k(delta_k: Tensor, sigma: Tensor, vt: Tensor) -> float:
    """κ_K (Eq. 3.15): singular-vector weighted energy vs isotropic ||ΔK||²/D."""
    dk = delta_k.reshape(-1, delta_k.shape[-1]).float()
    sig = sigma.float().reshape(-1)
    basis = vt.float()
    if basis.shape[0] == dk.shape[-1] and basis.shape[1] != dk.shape[-1]:
        basis = basis.T
    coords = dk @ basis.T
    energy = (coords**2).sum(dim=0)
    num = (sig**2 * energy).sum() / (sig**2).sum().clamp_min(1e-12)
    den = (dk**2).sum() / dk.shape[-1]
    return float(num / den.clamp_min(1e-12))


def concentration_v(delta_v: Tensor, attn: Tensor) -> float:
    """κ_V (Eq. 3.15): attention-weighted ||ΔV_p||² vs mean token energy."""
    dv = delta_v.reshape(-1, delta_v.shape[-1]).float()
    a2 = attn.float().reshape(-1) ** 2
    row_sq = (dv**2).sum(dim=-1)
    num = (a2 * row_sq).sum() / a2.sum().clamp_min(1e-12)
    den = row_sq.mean()
    return float(num / den.clamp_min(1e-12))


def concentration_isotropic(delta: Tensor) -> float:
    """Equal-σ complete basis → κ=1 for any Δ (Parseval)."""
    d = delta.shape[-1]
    eye = torch.eye(d, dtype=torch.float32)
    sigma = torch.ones(d, dtype=torch.float32)
    return concentration_k(delta, sigma, eye)
