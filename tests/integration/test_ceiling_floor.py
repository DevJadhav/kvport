from __future__ import annotations

from pathlib import Path

import pytest

from kvport.inject.bootstrap import bootstrap
from kvport.model_io.base import ToyAdapter

pytestmark = pytest.mark.cpu


def test_ceiling_floor_protocols(repo_root: Path) -> None:
    adapter = ToyAdapter(seed=1)
    text = (repo_root / "tests/golden/wikitext/sample.txt").read_text(encoding="utf-8")
    chunk = text.splitlines()[0]
    grid = adapter.tokenize(chunk)
    ceil = adapter.capture(grid)
    assert ceil.kv.shape[-2] == grid.length
    prefix = adapter.tokenize(chunk[: max(1, len(chunk) // 4)])
    floor = adapter.capture(prefix)
    last = grid.token_ids[:, -1]
    out = bootstrap(adapter, floor, last)
    assert out.forward_count == 1
