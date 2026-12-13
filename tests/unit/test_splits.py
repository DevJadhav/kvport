from __future__ import annotations

import pytest

from kvport.config import load_data_config
from kvport.data.splits import assert_disjoint, freeze_splits, load_splits

pytestmark = pytest.mark.cpu


def test_split_hashes_stable(tmp_path) -> None:
    cfg = load_data_config("fineweb_edu")
    a = freeze_splits(cfg, tmp_path / "splits.json")
    b = freeze_splits(cfg, tmp_path / "splits.json")
    assert a.hashes == b.hashes
    assert_disjoint(a)
    assert set(a.train).isdisjoint(a.test)
    assert set(a.selection).isdisjoint(a.dev)


def test_committed_split_hashes(repo_root) -> None:
    path = repo_root / "artifacts/manifests/data_splits.json"
    assert path.exists()
    m = load_splits(path)
    assert len(m.train) == 500
    assert len(m.test) == 256
    assert_disjoint(m)
