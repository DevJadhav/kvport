"""Immutable document splits. Ids are seed-derived; hashes are committed."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from kvport.config import ROOT, DataConfig

SPLIT_PATH = ROOT / "artifacts" / "manifests" / "data_splits.json"


@dataclass(frozen=True)
class SplitManifest:
    train: tuple[str, ...]
    selection: tuple[str, ...]
    dev: tuple[str, ...]
    audit: tuple[str, ...]
    test: tuple[str, ...]
    hashes: dict[str, str]


def _doc_id(seed: int, i: int) -> str:
    return hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()[:16]


def build_splits(cfg: DataConfig) -> SplitManifest:
    n = cfg.train_docs + cfg.selection_docs + cfg.dev_docs + cfg.test_docs
    ids = tuple(_doc_id(cfg.split_seed, i) for i in range(n))
    i0 = 0
    train = ids[i0 : i0 + cfg.train_docs]
    i0 += cfg.train_docs
    selection = ids[i0 : i0 + cfg.selection_docs]
    i0 += cfg.selection_docs
    dev = ids[i0 : i0 + cfg.dev_docs]
    i0 += cfg.dev_docs
    test = ids[i0 : i0 + cfg.test_docs]
    # audit is the last 50 of train (disjoint from selection/dev/test)
    audit = train[-50:] if len(train) >= 50 else train
    parts = {
        "train": train,
        "selection": selection,
        "dev": dev,
        "audit": audit,
        "test": test,
    }
    hashes = {k: hashlib.sha256(",".join(v).encode()).hexdigest() for k, v in parts.items()}
    return SplitManifest(
        train=train, selection=selection, dev=dev, audit=audit, test=test, hashes=hashes
    )


def assert_disjoint(m: SplitManifest) -> None:
    sets = {
        "train": set(m.train),
        "selection": set(m.selection),
        "dev": set(m.dev),
        "test": set(m.test),
    }
    # audit ⊂ train
    if not set(m.audit).issubset(set(m.train)):
        raise ValueError("audit must be a subset of train")
    for a in ("train", "selection", "dev", "test"):
        for b in ("train", "selection", "dev", "test"):
            if a >= b:
                continue
            inter = sets[a] & sets[b]
            if inter:
                raise ValueError(f"overlap {a}/{b}: {len(inter)}")


def freeze_splits(cfg: DataConfig, path: Path | None = None) -> SplitManifest:
    m = build_splits(cfg)
    assert_disjoint(m)
    path = path or SPLIT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "train": list(m.train),
        "selection": list(m.selection),
        "dev": list(m.dev),
        "audit": list(m.audit),
        "test": list(m.test),
        "hashes": m.hashes,
        "split_seed": cfg.split_seed,
        "data_revision": cfg.revision,
    }
    encoded = json.dumps(payload, sort_keys=True, indent=2)
    if path.exists():
        old = path.read_text()
        if old != encoded:
            # allow first write; subsequent must match
            old_obj = json.loads(old)
            if old_obj.get("hashes") != m.hashes:
                raise ValueError("split hashes changed; refuse to mutate frozen ids")
    path.write_text(encoded)
    return m


def load_splits(path: Path | None = None) -> SplitManifest:
    path = path or SPLIT_PATH
    obj = json.loads(path.read_text())
    return SplitManifest(
        train=tuple(obj["train"]),
        selection=tuple(obj["selection"]),
        dev=tuple(obj["dev"]),
        audit=tuple(obj["audit"]),
        test=tuple(obj["test"]),
        hashes=obj["hashes"],
    )
