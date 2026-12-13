"""Compiled mapper bundle for the serving / latency path.

``endpoint_mapped_kv`` (offline eval) rebuilds every per-head weight tensor from
NumPy on each call — a few GB of host->device copies per handoff inside a Python
loop, which dominates the incremental-handoff latency. Here the bundle is
staged once into stacked device tensors and the whole map is two batched
matmuls, one per role.

The heads of a layer share the same input, so their weights are stored side by
side as one ``[d_in, H*D]`` matrix per layer and applied with ``torch.bmm``. A
broadcast ``matmul`` over a separate head axis instead copies the input once per
head (``L_t * H * T * d_in`` elements: 24 GiB at 4096 tokens in bf16).

Numerically this matches ``endpoint_mapped_kv`` (no MLP bank) up to the compile
dtype; use ``dtype=torch.float32`` for an exact comparison, ``bfloat16`` for
speed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from kvport.mappers.bundle import MapperBundle


@dataclass
class CompiledBundle:
    wk_flat: Tensor  # [L_t, d_in, H*D], heads side by side
    bk: Tensor  # [L_t, H, D]
    wv_flat: Tensor
    bv: Tensor
    topk: list[list[int]]
    k: int
    l_t: int
    h: int
    d_in: int
    device: torch.device
    dtype: torch.dtype

    def _per_head(self, flat: Tensor) -> Tensor:
        return flat.view(self.l_t, self.d_in, self.h, -1).permute(0, 2, 1, 3)

    @property
    def wk(self) -> Tensor:
        """Per-head view ``[L_t, H, d_in, D]``."""
        return self._per_head(self.wk_flat)

    @property
    def wv(self) -> Tensor:
        return self._per_head(self.wv_flat)


def compile_bundle(
    bundle: MapperBundle, device: torch.device, *, dtype: torch.dtype = torch.bfloat16
) -> CompiledBundle:
    l_t = int(bundle.l_t)
    h = int(bundle.h_t)
    if l_t <= 0:
        from kvport.mappers.bundle import infer_l_t_from_keys

        l_t = infer_l_t_from_keys(list(bundle.weights))

    def _stack(src: dict[str, object], role: str) -> Tensor:
        per_layer = [
            torch.stack(
                [torch.as_tensor(src[bundle.key(t, hh, role)], dtype=dtype) for hh in range(h)]
            )
            for t in range(l_t)
        ]
        return torch.stack(per_layer)

    def _flat(w: Tensor) -> Tensor:  # [L_t, H, d_in, D] -> [L_t, d_in, H*D]
        return w.permute(0, 2, 1, 3).reshape(l_t, w.shape[2], -1).contiguous().to(device)

    wk = _stack(bundle.weights, "K")
    d_in = int(wk.shape[-2])
    wk_flat = _flat(wk)
    del wk
    wv_flat = _flat(_stack(bundle.weights, "V"))
    bk = _stack(bundle.biases, "K").to(device)
    bv = _stack(bundle.biases, "V").to(device)
    return CompiledBundle(
        wk_flat=wk_flat,
        bk=bk,
        wv_flat=wv_flat,
        bv=bv,
        topk=bundle.topk or [],
        k=int(bundle.k),
        l_t=l_t,
        h=h,
        d_in=d_in,
        device=device,
        dtype=dtype,
    )


def _build_x(g: Tensor, cb: CompiledBundle) -> Tensor:
    """``g``: gathered source role, ``[L_s, B, H, T, D]``. Returns ``[L_t, T, d_in]``
    in (layer, head, dim) feature order — matches ``features.build_x(stride=1)``."""
    l_s = int(g.shape[0])
    t = int(g.shape[-2])
    rows = []
    for tl in range(cb.l_t):
        layers = cb.topk[tl] if cb.topk else list(range(l_s))[: cb.k]
        sel = g[layers, 0]  # [k, H, T, D]
        rows.append(sel.permute(2, 0, 1, 3).reshape(t, -1))  # [T, k*H*D]
    return torch.stack(rows).to(device=cb.device, dtype=cb.dtype)  # [L_t, T, d_in]


def fast_map_kv(tgt_kv: Tensor, gk: Tensor, gv: Tensor, cb: CompiledBundle) -> Tensor:
    """Mapped target KV in content space (RoPE not applied), two batched matmuls."""
    mapped = tgt_kv.to(cb.device).clone()
    t_t = int(mapped.shape[-2])
    xk = _build_x(gk, cb)  # [L_t, T, d_in]
    xv = _build_x(gv, cb)

    def apply(x: Tensor, w_flat: Tensor, b: Tensor) -> Tensor:
        y = torch.bmm(x, w_flat)  # [L_t, T, H*D]
        y = y.view(cb.l_t, y.shape[1], cb.h, -1).permute(0, 2, 1, 3)
        return y + b.unsqueeze(2)  # [L_t, H, T, D]

    mk = apply(xk, cb.wk_flat, cb.bk)
    mv = apply(xv, cb.wv_flat, cb.bv)
    tm = min(int(xk.shape[1]), t_t)
    mapped[:, 0, 0, :, :tm, :] = mk[:, :, :tm, :].to(mapped.dtype)
    mapped[:, 1, 0, :, :tm, :] = mv[:, :, :tm, :].to(mapped.dtype)
    return mapped
