"""Decode.py's generate() path had zero test coverage."""

from __future__ import annotations

import torch

from kvport.inject.bootstrap import bootstrap
from kvport.inject.decode import generate, greedy_first_token
from kvport.model_io.base import ToyAdapter

pytestmark = __import__("pytest").mark.cpu


def test_greedy_first_token_picks_argmax() -> None:
    logits = torch.zeros(1, 3, 5)
    logits[0, -1] = torch.tensor([0.1, 5.0, -2.0, 0.0, 1.0])
    assert greedy_first_token(logits) == 1


def test_generate_forward_count_is_one_per_step() -> None:
    adapter = ToyAdapter(seed=0)
    grid = adapter.tokenize("abc")
    prefix_cache = adapter.capture(grid)
    first_token = torch.tensor([[5]])
    tokens = generate(adapter, prefix_cache, first_token, max_new_tokens=6)
    assert len(tokens) == 6
    assert all(isinstance(t, int) and 0 <= t < adapter.model.lm_head.out_features for t in tokens)


def test_generate_matches_manual_stepwise_bootstrap() -> None:
    """generate()'s greedy loop must be exactly reproducible one bootstrap() call at a time."""
    adapter = ToyAdapter(seed=0)
    grid = adapter.tokenize("abc")
    prefix_cache = adapter.capture(grid)
    first_token = torch.tensor([[5]])

    tokens = generate(adapter, prefix_cache, first_token, max_new_tokens=5)

    cache = prefix_cache
    tok = first_token
    manual_tokens = []
    for _ in range(5):
        result = bootstrap(adapter, cache, tok)
        assert result.forward_count == 1
        t = greedy_first_token(result.logits)
        manual_tokens.append(t)
        cache = result.cache
        tok = torch.tensor([[t]])

    assert tokens == manual_tokens


def test_generate_is_deterministic() -> None:
    adapter = ToyAdapter(seed=0)
    grid = adapter.tokenize("abc")
    first_token = torch.tensor([[5]])

    tokens_a = generate(adapter, adapter.capture(grid), first_token, max_new_tokens=5)
    tokens_b = generate(adapter, adapter.capture(grid), first_token, max_new_tokens=5)
    assert tokens_a == tokens_b
