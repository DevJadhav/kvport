"""Per-token KL(p_native || p_cand), JS, top-k in FP32."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass
class DistMetrics:
    kl: Tensor  # [T]
    js: Tensor
    top1: Tensor
    top5: Tensor
    mean_kl: float
    mean_js: float
    top1_acc: float
    top5_acc: float


def _probs(logits: Tensor) -> Tensor:
    return F.softmax(logits.to(torch.float32), dim=-1)


def dist_metrics(logits_ref: Tensor, logits_cand: Tensor) -> DistMetrics:
    p = _probs(logits_ref)
    q = _probs(logits_cand)
    log_p = torch.log(p.clamp_min(1e-12))
    log_q = torch.log(q.clamp_min(1e-12))
    kl = (p * (log_p - log_q)).sum(dim=-1)
    m = 0.5 * (p + q)
    log_m = torch.log(m.clamp_min(1e-12))
    js = 0.5 * (p * (log_p - log_m)).sum(dim=-1) + 0.5 * (q * (log_q - log_m)).sum(dim=-1)
    top1 = logits_ref.argmax(dim=-1) == logits_cand.argmax(dim=-1)
    k = min(5, logits_ref.shape[-1])
    ref_argmax = logits_ref.argmax(dim=-1)
    cand_top = logits_cand.topk(k, dim=-1).indices
    top5 = (cand_top == ref_argmax.unsqueeze(-1)).any(dim=-1)
    return DistMetrics(
        kl=kl,
        js=js,
        top1=top1,
        top5=top5,
        mean_kl=float(kl.mean()),
        mean_js=float(js.mean()),
        top1_acc=float(top1.float().mean()),
        top5_acc=float(top5.float().mean()),
    )


def kl_bernoulli(p: float, q: float) -> float:
    p = min(max(p, 1e-12), 1 - 1e-12)
    q = min(max(q, 1e-12), 1 - 1e-12)
    return (
        p * torch.log(torch.tensor(p / q)).item()
        + (1 - p) * torch.log(torch.tensor((1 - p) / (1 - q))).item()
    )
