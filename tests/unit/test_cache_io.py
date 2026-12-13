from __future__ import annotations

import pytest

from kvport.cache_contract.io import read_cache, write_cache
from kvport.model_io.base import ToyAdapter

pytestmark = pytest.mark.cpu


def test_written_bundle_revalidates(tmp_path) -> None:
    adapter = ToyAdapter(seed=0)
    cache = adapter.capture(adapter.tokenize("abcd"))
    sha = write_cache(tmp_path / "c", cache)
    loaded = read_cache(tmp_path / "c")
    assert loaded.kv.shape == cache.kv.shape
    assert sha == loaded.manifest_hash


def test_rerun_is_noop(tmp_path) -> None:
    from kvport.data.shards import run_shard

    n = {"ran": 0}

    def work() -> None:
        n["ran"] += 1

    hashes = {"a": "1"}
    assert run_shard(tmp_path / "s", "job1", hashes, work) is True
    assert run_shard(tmp_path / "s", "job1", hashes, work) is False
    assert n["ran"] == 1
