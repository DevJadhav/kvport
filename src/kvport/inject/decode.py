"""Greedy decode from bootstrap logits + prefix cache."""

from __future__ import annotations

import torch
from torch import Tensor

from kvport.inject.bootstrap import bootstrap
from kvport.types import CanonicalCache, FrozenModelAdapter


def greedy_first_token(logits: Tensor) -> int:
    return int(logits[0, -1].argmax().item())


def generate(
    adapter: FrozenModelAdapter,
    prefix: CanonicalCache,
    first_token: Tensor,
    max_new_tokens: int = 32,
) -> list[int]:
    result = bootstrap(adapter, prefix, first_token)
    tokens = [greedy_first_token(result.logits)]
    cache = result.cache
    for _ in range(max_new_tokens - 1):
        nxt = torch.tensor([[tokens[-1]]], dtype=torch.int64)
        result = bootstrap(adapter, cache, nxt)
        tokens.append(greedy_first_token(result.logits))
        cache = result.cache
    return tokens
