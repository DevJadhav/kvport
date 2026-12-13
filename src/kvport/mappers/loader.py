"""Cached-feature loader. The test/ prefix is unreachable by construction."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np


class FeatureLoaderError(RuntimeError):
    pass


class CachedFeatureLoader:
    def __init__(self, root: Path, split: str, batch_size: int = 4096):
        if split == "test":
            raise FeatureLoaderError("trainer cannot read test prefix")
        from kvport.data.seal import listed_trainer_prefixes, trainer_open_prefix

        self.root = Path(root)
        trainer_open_prefix(self.root, split)
        # listed_trainer_prefixes() excludes "test" by construction — this is
        # informational (what the trainer can see), not a second gate. The
        # real guard is the split == "test" check above.
        self._listed_prefixes = listed_trainer_prefixes(self.root)
        self.split = split
        self.batch_size = batch_size
        self._arrays: list[tuple[np.ndarray, np.ndarray]] = []

    def add(self, x: np.ndarray, y: np.ndarray) -> None:
        self._arrays.append((x, y))

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if not self._arrays:
            return
        x = np.concatenate([a[0] for a in self._arrays], axis=0)
        y = np.concatenate([a[1] for a in self._arrays], axis=0)
        n = x.shape[0]
        for i in range(0, n, self.batch_size):
            yield x[i : i + self.batch_size], y[i : i + self.batch_size]
