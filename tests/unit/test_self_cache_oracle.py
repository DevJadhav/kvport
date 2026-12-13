"""Statistical self-cache oracle.

Spec: own-cache re-injection + 1 bootstrap token vs ordinary prefill, over many prompts,
checked against numerics.yaml's bf16.mean_kl_self_cache, bf16.top1_self_cache, and
bf16.greedy_first_token. A single-prompt check can't validate a population statistic;
this runs many prompts against the toy model and computes the same aggregate metrics.
The real Llama/Qwen3 confirmation over 1,000 prompts needs GPU + real weights and is
deferred to item 7 — this establishes the oracle machinery and confirms the toy model
(an exact, hand-differentiable rotary decoder) passes its own gate cleanly.
"""

from __future__ import annotations

import random
import string

import torch

from kvport.inject.bootstrap import bootstrap
from kvport.metrics.distribution import dist_metrics
from kvport.model_io.base import ToyAdapter
from kvport.types import TokenGrid

N_PROMPTS = 200


def _random_prompt(rng: random.Random, min_len: int = 3, max_len: int = 24) -> str:
    n = rng.randint(min_len, max_len)
    return "".join(rng.choice(string.ascii_lowercase + " ") for _ in range(n))


def _prefix_grid(grid: TokenGrid) -> TokenGrid:
    from dataclasses import replace

    return replace(
        grid,
        token_ids=grid.token_ids[:, :-1],
        byte_spans=grid.byte_spans[:, :-1],
        special_mask=grid.special_mask[:, :-1],
        position_ids=grid.position_ids[:, :-1],
    )


def test_self_cache_oracle_meets_thresholds(numerics) -> None:
    adapter = ToyAdapter(adds_bos=False, seed=0)
    rng = random.Random(0)

    ref_logits = []
    cand_logits = []
    for _ in range(N_PROMPTS):
        text = _random_prompt(rng)
        grid = adapter.tokenize(text)
        if grid.length < 2:
            continue
        full = adapter.model(grid.token_ids).logits[0, -1:]
        prefix_cache = adapter.capture(_prefix_grid(grid))
        last = grid.token_ids[:, -1]
        result = bootstrap(adapter, prefix_cache, last)
        assert result.forward_count == 1
        ref_logits.append(full)
        cand_logits.append(result.logits[0, -1:])

    ref = torch.cat(ref_logits, dim=0)
    cand = torch.cat(cand_logits, dim=0)
    metrics = dist_metrics(ref, cand)

    assert metrics.mean_kl <= numerics["bf16"]["mean_kl_self_cache"]
    assert metrics.top1_acc >= numerics["bf16"]["top1_self_cache"]
    assert metrics.top1_acc >= numerics["bf16"]["greedy_first_token"]

    max_abs_delta = (ref - cand).abs().max()
    assert float(max_abs_delta) <= numerics["fp32"]["dlogit_self_cache"]
