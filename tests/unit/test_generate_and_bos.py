from __future__ import annotations

import pytest
import torch

from kvport.inject.bos import load_bos_fixture, save_bos_fixture
from kvport.inject.decode import generate
from kvport.model_io.base import ToyAdapter

pytestmark = pytest.mark.cpu


def test_bos_fixture_roundtrip_on_disk(tmp_path) -> None:
    adapter = ToyAdapter(adds_bos=True, seed=0)
    bos = adapter.capture(adapter.tokenize(""))
    path = tmp_path / "llama_bos.pt"
    save_bos_fixture(path, bos.kv, revision="toyrev01")
    loaded = load_bos_fixture(path, revision="toyrev01")
    assert torch.equal(loaded, bos.kv.cpu())
    with pytest.raises(ValueError):
        load_bos_fixture(path, revision="other")


def test_generate_does_not_prefill_prompt_length() -> None:
    adapter = ToyAdapter(seed=0)
    grid = adapter.tokenize("hello")
    prefix = adapter.capture(grid)
    first = grid.token_ids[:, -1]
    tokens = generate(adapter, prefix, first, max_new_tokens=32)
    assert len(tokens) == 32
    # generate's last bootstrap used exactly one forward, not prompt length
    assert adapter.model.forward_count == 1
    assert grid.length != 32


def test_edge_prompts_empty_one_token_special() -> None:
    adapter = ToyAdapter(adds_bos=True, seed=0)
    empty = adapter.tokenize("")
    assert empty.length == 1
    one = adapter.tokenize("a")
    assert one.length == 2
    cache = adapter.capture(one)
    assert cache.kv.shape[-2] == one.length
