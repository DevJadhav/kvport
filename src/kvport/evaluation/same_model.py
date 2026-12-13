"""Same-model full-path control. GPU 8B is gated on a passing injection oracle."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from kvport.inject.assemble import assemble_mapped
from kvport.inject.bootstrap import bootstrap
from kvport.mappers.apply import apply_layer
from kvport.mappers.bundle import MapperBundle
from kvport.mappers.features import DEFAULT_STRIDE, build_x
from kvport.mappers.layer_select import (
    r2_matrix,
    r2_score,
    save_r2_heatmap,
    selection_hash,
    top_k_grid,
)
from kvport.mappers.ridge import (
    LAMBDA_GRID,
    PAPER_BASELINE_LAMBDA,
    RidgeStats,
    inertness_curve,
    select_lambda,
    solve_ridge,
    write_inertness_json,
)
from kvport.metrics.internal import concentration_isotropic, native_attn_cosine
from kvport.metrics.stats import recovery
from kvport.types import CanonicalCache, FrozenModelAdapter, TokenGrid


def recovery_meets_same_model(
    ll_cand, ll_floor, ll_ceil, numerics: dict[str, Any], *, min_gap: float = 1e-3
) -> dict[str, Any]:
    rec = recovery(np.asarray(ll_cand), np.asarray(ll_floor), np.asarray(ll_ceil), min_gap=min_gap)
    threshold = float(numerics["same_model_recovery"])
    return {
        **{k: rec[k] for k in ("mean", "n", "excluded")},
        "threshold": threshold,
        "pass": bool(rec["n"] > 0 and rec["mean"] >= threshold),
    }


def squeeze_kv(kv: Tensor) -> tuple[Tensor, Tensor]:
    """Canonical [L, 2, B, H, T, D] → K, V [L, H, T, D] (batch 0)."""
    k = kv[:, 0, 0]
    v = kv[:, 1, 0]
    return k, v


def _token_features(layer: Tensor, *, stride: int) -> np.ndarray:
    """layer [H, T, D] → [T', H*D] in (head, dim) order."""
    feat = build_x([layer if isinstance(layer, Tensor) else torch.as_tensor(layer)], stride=stride)
    return feat.detach().cpu().numpy().astype(np.float64)


def _split_idx(n: int) -> tuple[np.ndarray, np.ndarray]:
    cut = max(n // 2, 1)
    return np.arange(0, cut), np.arange(cut, n)


def r2_matrix_same_model(
    layers: Tensor,
    *,
    split: str,
    stride: int = DEFAULT_STRIDE,
) -> np.ndarray:
    """Single-source ridge R² [L_s × L_t] on the held-out half of strided tokens."""
    n_layers = int(layers.shape[0])
    flats = [_token_features(layers[i], stride=stride) for i in range(n_layers)]
    n = flats[0].shape[0]
    sel, val = _split_idx(n)
    y_target = []
    yhat = np.zeros((n_layers, n_layers, val.size, flats[0].shape[1]), dtype=np.float64)
    for t in range(n_layers):
        y_target.append(flats[t][val])
        for s in range(n_layers):
            stats = RidgeStats.empty(flats[s].shape[1], flats[t].shape[1])
            stats.add(flats[s][sel], flats[t][sel])
            sol = solve_ridge(stats, PAPER_BASELINE_LAMBDA, center=True)
            yhat[s, t] = flats[s][val] @ sol.weight + sol.bias
    stacked = np.stack(y_target, axis=0)
    return r2_matrix(stacked, yhat, split=split)


def q_metric_qtq(sampled_q: Tensor, *, layer: int = 0) -> np.ndarray:
    """M = QᵀQ on a small Q-hook fixture. sampled_q [L, H_q, m, D]."""
    q = sampled_q[layer].reshape(-1, sampled_q.shape[-1]).detach().cpu().numpy().astype(np.float64)
    m = q.T @ q
    d = m.shape[0]
    m = m + 1e-6 * np.eye(d, dtype=np.float64)
    return m


def _prefix_grid(grid: TokenGrid) -> TokenGrid:
    return replace(
        grid,
        token_ids=grid.token_ids[:, :-1],
        byte_spans=grid.byte_spans[:, :-1],
        special_mask=grid.special_mask[:, :-1],
        position_ids=grid.position_ids[:, :-1],
    )


def _last_token_ll(logits: Tensor, token_id: Tensor) -> float:
    row = logits.float().reshape(-1, logits.shape[-1])[-1]
    tid = int(token_id.reshape(-1)[-1].item())
    return float(F.log_softmax(row, dim=-1)[tid])


def identity_bootstrap_lls(adapter: FrozenModelAdapter, texts: list[str]) -> dict[str, np.ndarray]:
    """Ceiling = native prefix bootstrap; candidate = assembled identity KV; floor = noise."""
    ll_ceil: list[float] = []
    ll_cand: list[float] = []
    ll_floor: list[float] = []
    for text in texts:
        grid = adapter.tokenize(text)
        if grid.length < 3:
            continue
        q_pos = torch.arange(min(8, grid.length), dtype=torch.int64)
        cache = adapter.capture(grid, q_positions=q_pos)
        prefix = CanonicalCache(
            kv=cache.kv[..., :-1, :].contiguous(),
            rope_applied=cache.rope_applied,
            grid=_prefix_grid(grid),
            manifest_hash=cache.manifest_hash,
            capture_point=cache.capture_point,
            model_revision=cache.model_revision,
            sampled_q=cache.sampled_q,
        )
        last = grid.token_ids[:, -1:]
        ceil = bootstrap(adapter, prefix, last)
        k, v = prefix.kv[:, 0], prefix.kv[:, 1]
        cos, sin = adapter.rotary_cos_sin(prefix.grid.position_ids[0])
        assembled = assemble_mapped(
            k,
            v,
            prefix.grid,
            cos,
            sin,
            model_revision=prefix.model_revision,
            rope_policy="strip_no_reapply",
        )
        cand = bootstrap(adapter, assembled, last)
        floor_cache = replace(
            prefix,
            kv=torch.randn_like(prefix.kv.float()).to(dtype=prefix.kv.dtype),
        )
        floor = bootstrap(adapter, floor_cache, last)
        ll_ceil.append(_last_token_ll(ceil.logits, last))
        ll_cand.append(_last_token_ll(cand.logits, last))
        ll_floor.append(_last_token_ll(floor.logits, last))
    return {
        "ceiling": np.asarray(ll_ceil, dtype=np.float64),
        "candidate": np.asarray(ll_cand, dtype=np.float64),
        "floor": np.asarray(ll_floor, dtype=np.float64),
    }


def synthetic_same_model_layers(
    *,
    n_layers: int = 4,
    n_heads: int = 2,
    n_tokens: int = 256,
    dim: int = 8,
    seed: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Layer-idiosyncratic K/V plus a shared component; Q fixture for M=QᵀQ."""
    rng = np.random.default_rng(seed)
    shared = rng.standard_normal((n_heads, n_tokens, dim)) * 0.25
    k = np.stack([shared + rng.standard_normal((n_heads, n_tokens, dim)) for _ in range(n_layers)])
    v = np.stack([shared + rng.standard_normal((n_heads, n_tokens, dim)) for _ in range(n_layers)])
    q = rng.standard_normal((n_layers, n_heads, 8, dim))
    return (
        torch.as_tensor(k, dtype=torch.float32),
        torch.as_tensor(v, dtype=torch.float32),
        torch.as_tensor(q, dtype=torch.float32),
    )


def fit_identity_bundle(k: Tensor, *, stride: int = DEFAULT_STRIDE) -> MapperBundle:
    """k=1 self ridge per layer/head (same-model). k: [L, H, T, D]."""
    n_layers, n_heads, _t, d = (int(x) for x in k.shape)
    bundle = MapperBundle(k=1, l_t=n_layers, h_t=n_heads, d_in=n_heads * d, d_out=d)
    topk: list[list[int]] = []
    for layer in range(n_layers):
        topk.append([layer])
        x = _token_features(k[layer], stride=stride)
        for head in range(n_heads):
            y = k[layer, head, ::stride].detach().cpu().numpy().astype(np.float64)
            stats = RidgeStats.empty(x.shape[1], d)
            stats.add(x, y)
            sol = solve_ridge(stats, PAPER_BASELINE_LAMBDA, center=True)
            bundle.add(layer, head, "K", sol.weight, sol.bias)
            bundle.add(layer, head, "V", sol.weight, sol.bias)
    bundle.topk = topk
    bundle.lambda_ = PAPER_BASELINE_LAMBDA
    return bundle


def run_same_model_control(
    *,
    numerics: dict[str, Any],
    k: Tensor | None = None,
    v: Tensor | None = None,
    sampled_q: Tensor | None = None,
    adapter: FrozenModelAdapter | None = None,
    texts: list[str] | None = None,
    out_dir: Path | None = None,
    name: str = "identity",
    stride: int = DEFAULT_STRIDE,
    split: str = "selection",
) -> dict[str, Any]:
    """Layer selection, λ sensitivity, apply and recovery on one model. Synthetic K/V if omitted."""
    if k is None and v is None:
        k, v, sampled_q = synthetic_same_model_layers()
    elif k is None or v is None:
        raise ValueError("K and V must be provided together")
    elif sampled_q is None:
        sampled_q = torch.randn(k.shape[0], k.shape[1], 8, k.shape[-1])
    r2_k = r2_matrix_same_model(k, split=split, stride=stride)
    r2_v = r2_matrix_same_model(v, split=split, stride=stride)
    diag_k = np.diag(r2_k)
    diag_v = np.diag(r2_v)
    r2_limit = float(numerics["same_model_r2_diagonal"])
    layer_r2_ok = bool(diag_k.min() >= r2_limit and diag_v.min() >= r2_limit)
    grid = top_k_grid(0.5 * (r2_k + r2_v))
    self_first = all(row[0] == i for i, row in enumerate(grid["1"]))
    hashes = {key: selection_hash(sel) for key, sel in grid.items()}

    flats0 = _token_features(k[0], stride=stride)
    y0 = k[0, 0, ::stride].detach().cpu().numpy().astype(np.float64)
    sel, val = _split_idx(flats0.shape[0])
    val_kl: dict[float, float] = {}
    for lam in LAMBDA_GRID:
        stats = RidgeStats.empty(flats0.shape[1], y0.shape[1])
        stats.add(flats0[sel], y0[sel])
        sol = solve_ridge(stats, lam, center=True)
        pred = flats0[val] @ sol.weight + sol.bias
        val_kl[float(lam)] = float(((y0[val] - pred) ** 2).mean())
    chosen = select_lambda(val_kl, split="validation")
    flatness = float(max(val_kl.values()) - min(val_kl.values()))

    stats_in = RidgeStats.empty(flats0.shape[1], y0.shape[1])
    stats_in.add(flats0, y0)
    metric = q_metric_qtq(sampled_q, layer=0)
    # Weighted solver is D×D (head dim); build a D-dim fixture from Q.
    d = int(sampled_q.shape[-1])
    rng = np.random.default_rng(0)
    x_d = rng.standard_normal((max(d + 8, 32), d))
    w_true = rng.standard_normal((d, d))
    y_d = x_d @ w_true
    stats_d = RidgeStats.empty(d, d)
    stats_d.add(x_d, y_d)
    curve = inertness_curve(stats_d, metric)

    if out_dir is not None:
        out_dir = Path(out_dir)
        save_r2_heatmap(out_dir / f"r2_heatmap_{name}_k.csv", r2_k)
        save_r2_heatmap(out_dir / f"r2_heatmap_{name}_v.csv", r2_v)
        write_inertness_json(out_dir / "ridge_lambda_inertness.json", curve)

    bundle = fit_identity_bundle(k, stride=stride)
    x_full = build_x([k[0]], stride=1)
    mapped_k, mapped_v = apply_layer(x_full, bundle, 0, n_heads=int(k.shape[1]))
    apply_ok = bool(
        torch.isfinite(mapped_k.float()).all() and torch.isfinite(mapped_v.float()).all()
    )

    q0, k0, v0 = sampled_q[0], k[0], v[0]
    attn_cos = native_attn_cosine(q0, k0, v0)
    kappa = concentration_isotropic(k[0] + 0.01 * torch.randn_like(k[0]))
    attention_ok = bool(attn_cos >= float(numerics["native_attn_cosine"]))

    rec: dict[str, Any] = {"pass": False, "mean": None, "n": 0, "note": "no adapter"}
    if adapter is not None:
        docs = texts or [
            "same-model control document one",
            "same-model control document two",
            "same-model control document three",
            "identity tokenizer endpoint mapper",
        ]
        lls = identity_bootstrap_lls(adapter, docs)
        rec = recovery_meets_same_model(lls["candidate"], lls["floor"], lls["ceiling"], numerics)

    return {
        "name": name,
        "layer_r2_k": r2_k.tolist(),
        "layer_r2_v": r2_v.tolist(),
        "layer_r2_diag_k": diag_k.tolist(),
        "layer_r2_diag_v": diag_v.tolist(),
        "layer_r2_pass": layer_r2_ok,
        "topk_self_first": bool(self_first),
        "topk_hashes": hashes,
        "lambda_rel_frobenius": curve["rel_frobenius"],
        "lambda_grid": curve["lambda"],
        "lambda_val_mse": {str(k_): v_ for k_, v_ in val_kl.items()},
        "lambda_chosen": chosen,
        "lambda_paper": PAPER_BASELINE_LAMBDA,
        "lambda_flat_span": flatness,
        "mapper_apply_finite": apply_ok,
        "mapped_shape": list(mapped_k.shape),
        "identity_recovery": rec,
        "attention_cosine": attn_cos,
        "attention_kappa_isotropic": kappa,
        "attention_pass": attention_ok,
        "stride": stride,
        "r2_score_self": float(r2_score(flats0[val], flats0[val])),
    }
