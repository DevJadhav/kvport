"""RoPE strip/apply. Cos/sin come from the model's rotary module, never recomputed by hand."""

from __future__ import annotations

import torch
from torch import Tensor


class RopeError(ValueError):
    pass


def rotate_half(x: Tensor) -> Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x, cos, sin broadcast on [..., T, D]. Computed and returned in FP32.

    RoPE math never runs in BF16: chaining apply/strip through a BF16 cast at each
    step compounds rounding error past the spec's tolerance. Callers quantize to the
    cache's storage dtype (BF16) only once, at the storage boundary.
    """
    x32 = x.to(torch.float32)
    cos = _broadcast_cis(cos, x32)
    sin = _broadcast_cis(sin, x32)
    return x32 * cos + rotate_half(x32) * sin


def strip_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Inverse rotation: R^T x = x cos - rotate_half(x) sin. Computed and returned in FP32."""
    x32 = x.to(torch.float32)
    cos = _broadcast_cis(cos, x32)
    sin = _broadcast_cis(sin, x32)
    return x32 * cos - rotate_half(x32) * sin


def _broadcast_cis(cis: Tensor, x: Tensor) -> Tensor:
    cis = cis.to(dtype=torch.float32, device=x.device)
    if cis.shape[-1] == x.shape[-1] // 2:
        cis = torch.cat([cis, cis], dim=-1)
    while cis.ndim < x.ndim:
        cis = cis.unsqueeze(0)
    return cis


def apply_rope(
    content: Tensor, positions: Tensor, cos: Tensor, sin: Tensor, *, role: str
) -> Tensor:
    if role != "K":
        raise RopeError("values bypass RoPE; V must not enter rotation code")
    return apply_rotary(content, cos, sin)


def strip_rope(keys: Tensor, positions: Tensor, cos: Tensor, sin: Tensor, *, role: str) -> Tensor:
    if role != "K":
        raise RopeError("values bypass RoPE; V must not enter rotation code")
    return strip_rotary(keys, cos, sin)


def toy_cos_sin(
    positions: Tensor, dim: int, theta: float = 10000.0, *, device: torch.device | None = None
) -> tuple[Tensor, Tensor]:
    """Reference rotate-half frequencies for tests and the toy adapter. Not used on real models."""
    device = device or positions.device
    pos = positions.to(dtype=torch.float32, device=device).reshape(-1)
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def relative_position_inner(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """⟨R(q) c_q, R(p) c_k⟩ should equal c_q^T R(q-p) c_k for rotate-half RoPE."""
    q_r = apply_rotary(q, cos[: q.shape[-2]], sin[: q.shape[-2]])
    k_r = apply_rotary(k, cos[: k.shape[-2]], sin[: k.shape[-2]])
    return (q_r * k_r).sum(dim=-1)


def compose(
    keys_source: Tensor,
    op: object,
    cos_source: Tensor,
    sin_source: Tensor,
    cos_target: Tensor,
    sin_target: Tensor,
    *,
    role: str = "K",
) -> Tensor:
    """strip_source → transport gather → apply_target. K only."""
    from kvport.transport.gather import gather

    stripped = strip_rope(keys_source, keys_source.new_zeros(1), cos_source, sin_source, role=role)
    transported = gather(stripped, op)  # type: ignore[arg-type]
    return apply_rope(transported, transported.new_zeros(1), cos_target, sin_target, role=role)


def rotary_from_module(rotary_emb: object, positions: Tensor) -> tuple[Tensor, Tensor]:
    """Pull cos/sin from a HuggingFace rotary embedding; never recompute inv_freq."""
    pos = positions
    if pos.ndim == 1:
        pos = pos.unsqueeze(0)
    try:
        cos, sin = rotary_emb(pos)
    except TypeError:
        dummy = torch.zeros(pos.shape[0], pos.shape[-1], 1, device=pos.device)
        out = rotary_emb(dummy, pos)
        if isinstance(out, tuple):
            cos, sin = out
        else:
            raise RopeError("rotary module did not return cos/sin") from None
    return cos, sin
