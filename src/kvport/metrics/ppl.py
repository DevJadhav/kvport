"""Prefix perplexity protocol (Heo et al. App. D analogue)."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

PREFIX_TOKENS = 1024
CHUNK_TOKENS = 2048


def nll_from_logits(logits: Tensor, labels: Tensor) -> Tensor:
    """logits [T, V], labels [T] for positions being scored."""
    logp = F.log_softmax(logits.to(torch.float32), dim=-1)
    return -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def prefix_ppl(nll: Tensor) -> float:
    return float(math.exp(float(nll.mean())))


def next_token_nll(logits: Tensor, input_ids: Tensor) -> Tensor:
    """logits[t] predicts input_ids[t+1]. Returns NLL for ids[1:]."""
    return nll_from_logits(logits[:-1], input_ids[1:])


def prefix_suffix_nll(
    logits: Tensor,
    input_ids: Tensor,
    *,
    prefix_len: int = PREFIX_TOKENS,
) -> Tensor:
    """NLL of tokens after the prefix (ids[prefix_len:]), 1-indexed tokens prefix_len+1..T."""
    nll_all = next_token_nll(logits, input_ids)
    return nll_all[prefix_len - 1 :]


def iter_nonoverlapping_chunks(token_ids: Tensor, chunk: int = CHUNK_TOKENS) -> list[Tensor]:
    ids = token_ids.reshape(-1)
    out: list[Tensor] = []
    for start in range(0, int(ids.numel()) - chunk + 1, chunk):
        out.append(ids[start : start + chunk])
    return out


def native_equals_full_forward_rel(
    ppl_prefix: float,
    ppl_full: float,
) -> float:
    return abs(ppl_prefix - ppl_full) / max(abs(ppl_full), 1e-12)
