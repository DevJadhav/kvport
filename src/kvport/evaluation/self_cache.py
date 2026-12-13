"""Self-cache oracle: injected native prefix + one bootstrap vs full prefill."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor

from kvport.inject.bootstrap import bootstrap
from kvport.metrics.distribution import DistMetrics, dist_metrics
from kvport.types import FrozenModelAdapter, TokenGrid


@dataclass(frozen=True)
class OracleResult:
    n: int
    mean_kl: float
    top1_acc: float
    greedy_acc: float
    max_abs_dlogit: float
    dtype: str
    metrics: DistMetrics
    per_prompt_kl: tuple[float, ...] = ()


def _prefix_grid(grid: TokenGrid) -> TokenGrid:
    return replace(
        grid,
        token_ids=grid.token_ids[:, :-1],
        byte_spans=grid.byte_spans[:, :-1],
        special_mask=grid.special_mask[:, :-1],
        position_ids=grid.position_ids[:, :-1],
    )


def run_self_cache_oracle(
    adapter: FrozenModelAdapter,
    texts: list[str],
    *,
    logits_dtype: torch.dtype = torch.float32,
) -> OracleResult:
    ref_rows: list[Tensor] = []
    cand_rows: list[Tensor] = []
    n = 0
    for text in texts:
        grid = adapter.tokenize(text)
        if grid.length < 2:
            continue
        ids = grid.token_ids
        model = getattr(adapter, "loaded", None)
        if model is not None:
            from kvport.cache_contract.adapters import layer_pairs_to_joint
            from kvport.model_io.base import _layer_kv, forward_last_logit
            from kvport.types import CanonicalCache

            device = next(model.model.parameters()).device
            ids_dev = ids.to(device)
            with torch.no_grad():
                full_out = forward_last_logit(model.model, ids_dev, use_cache=True)
            # Metrics are always FP32. logits_dtype labels the weight dtype, not a
            # second quantization of already-computed logits.
            full = full_out.logits[0, -1:].float()
            del full_out
            # Path B: genuine prefix-length prefill (not crop of the full-T cache).
            # Causal exactness matches crop; bf16 kernels may not.
            with torch.no_grad():
                prefix_out = model.model(ids_dev[:, :-1], use_cache=True)
            pairs = [
                tuple(t.detach().cpu() for t in _layer_kv(prefix_out.past_key_values, layer))
                for layer in range(model.cfg.expected_layers)
            ]
            prefix = CanonicalCache(
                kv=layer_pairs_to_joint(pairs).contiguous(),
                rope_applied=True,
                grid=_prefix_grid(grid),
                manifest_hash="",
                capture_point=model.cfg.capture_point,
                model_revision=model.cfg.revision,
            )
            del prefix_out
        else:
            full = adapter.model(ids).logits[0, -1:].to(logits_dtype)  # type: ignore[attr-defined]
            prefix = adapter.capture(_prefix_grid(grid))
        last = grid.token_ids[:, -1]
        result = bootstrap(adapter, prefix, last)
        if result.forward_count != 1:
            raise RuntimeError(f"oracle forward_count={result.forward_count}, expected 1")
        ref_rows.append(full.detach().cpu().float())
        cand_rows.append(result.logits[0, -1:].detach().cpu().float())
        n += 1
    if n == 0:
        raise RuntimeError("self-cache oracle received no eligible prompts")
    ref = torch.cat(ref_rows, dim=0)
    cand = torch.cat(cand_rows, dim=0)
    metrics = dist_metrics(ref, cand)
    max_abs = float((ref - cand).abs().max())
    per_prompt = tuple(float(k) for k in metrics.kl.detach().cpu().tolist())
    return OracleResult(
        n=n,
        mean_kl=metrics.mean_kl,
        top1_acc=metrics.top1_acc,
        greedy_acc=metrics.top1_acc,
        max_abs_dlogit=max_abs,
        dtype=str(logits_dtype).replace("torch.", ""),
        metrics=metrics,
        per_prompt_kl=per_prompt,
    )


def oracle_passes(result: OracleResult, numerics: dict[str, Any], *, kind: str) -> bool:
    if kind == "fp32":
        return result.max_abs_dlogit <= numerics["fp32"]["dlogit_self_cache"]
    return (
        result.mean_kl <= numerics["bf16"]["mean_kl_self_cache"]
        and result.top1_acc >= numerics["bf16"]["top1_self_cache"]
        and result.greedy_acc >= numerics["bf16"]["greedy_first_token"]
    )
