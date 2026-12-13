from __future__ import annotations

from pathlib import Path

import pytest

from kvport.data.seal import (
    MountError,
    SealError,
    listed_trainer_prefixes,
    seal_prefix,
    trainer_open_prefix,
    write_under,
)
from kvport.evaluation.runner import row_schema_fields
from kvport.mappers.loader import CachedFeatureLoader, FeatureLoaderError
from kvport.resources import trainer_may_mount

pytestmark = pytest.mark.cpu


def test_trainer_cannot_mount_test_prefix(tmp_path: Path) -> None:
    assert trainer_may_mount("train") is True
    assert trainer_may_mount("test") is False
    CachedFeatureLoader(tmp_path, split="dev")
    with pytest.raises(FeatureLoaderError):
        CachedFeatureLoader(tmp_path, split="test")
    with pytest.raises(MountError, match="trainer cannot mount test"):
        trainer_open_prefix(tmp_path, "test")
    trainer_open_prefix(tmp_path, "train")


def test_trainer_does_not_list_test_prefix(tmp_path: Path) -> None:
    (tmp_path / "train").mkdir()
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "secret.npy").write_bytes(b"x")
    names = listed_trainer_prefixes(tmp_path)
    assert "train" in names
    assert "test" not in names
    loader = CachedFeatureLoader(tmp_path, split="train")
    assert "test" not in loader._listed_prefixes


def test_post_seal_write_fails(tmp_path: Path) -> None:
    prefix = tmp_path / "train"
    write_under(prefix, "shard.json", "{}\n")
    seal_prefix(prefix)
    with pytest.raises(SealError, match="post-seal write"):
        write_under(prefix, "late.json", "{}\n")
    assert not (prefix / "late.json").exists()
    # existing shard remains
    assert (prefix / "shard.json").exists()


def test_cell_runner_row_schema() -> None:
    fields = row_schema_fields()
    assert "mean_kl" in fields and "mapper_sha" in fields and "split_hash" in fields
