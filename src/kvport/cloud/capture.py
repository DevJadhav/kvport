"""Cross-family 8B capture after within-family PASS.

10 shards × 1 A100. Writes under /vol/features/cross_family, never under
/vol/features/reproduce. Trainer cannot mount test/.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from kvport.data.cross_family import load_cross_family_config, truncate_to_receiver_bytes
from kvport.data.seal import trainer_open_prefix
from kvport.data.splits import load_splits
from kvport.evaluation.capture_gate import capture_may_launch

SRC = "qwen3_8b_base"
TGT = "llama31_8b"
CAPTURE_SHARDS = 10
_COMMIT_EVERY = 10


def features_root() -> Path:
    return Path(os.environ.get("KVPORT_FEATURES", "/vol/features")) / "cross_family"


def shard_indices(n_docs: int, shard_i: int, n_shards: int = CAPTURE_SHARDS) -> list[int]:
    if not (0 <= shard_i < n_shards):
        raise ValueError(f"shard_i {shard_i} not in [0, {n_shards})")
    return [i for i in range(n_docs) if i % n_shards == shard_i]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _texts_path() -> Path:
    return features_root() / "calibration_texts.jsonl"


def _doc_path(split: str, model_key: str, i: int) -> Path:
    return features_root() / split / model_key / f"doc_{i:04d}"


def _commit() -> None:
    try:
        import modal
    except ImportError:
        return
    try:
        modal.Volume.from_name("kvport-features").commit()
    except Exception as exc:  # noqa: BLE001
        print(f"capture features commit skipped: {exc}", flush=True)


def _reload() -> None:
    try:
        import modal
    except ImportError:
        return
    try:
        modal.Volume.from_name("kvport-features").reload()
    except Exception as exc:  # noqa: BLE001
        print(f"capture features reload skipped: {exc}", flush=True)


def _require_within_family_pass(root: Path | None = None) -> dict[str, Any] | None:
    from kvport.config import ROOT

    gate = capture_may_launch(root or ROOT)
    if gate.get("blocked"):
        return {"blocked": True, "launched": False, **gate}
    return None


def split_for_index(i: int) -> str:
    """Map linear FineWeb index onto sealed split names (test is evaluator-only)."""
    cfg = load_cross_family_config()
    if i < cfg.train_docs:
        return "train"
    i -= cfg.train_docs
    if i < cfg.selection_docs:
        return "selection"
    i -= cfg.selection_docs
    if i < cfg.dev_docs:
        return "dev"
    return "test"


def n_capture_docs() -> int:
    cfg = load_cross_family_config()
    return int(cfg.train_docs + cfg.selection_docs + cfg.dev_docs + cfg.test_docs)


def _hf_tokenizer(model_key: str) -> Any:
    from transformers import AutoTokenizer

    from kvport.config import load_model_config

    cfg = load_model_config(model_key)
    return AutoTokenizer.from_pretrained(
        cfg.tokenizer_repo_id,
        revision=cfg.tokenizer_revision,
        use_fast=True,
    )


def prepare_corpus(*, root: Path | None = None) -> dict[str, Any]:
    """Freeze dual-tokenizer FineWeb texts on the features volume. CPU/tokenizer only."""
    blocked = _require_within_family_pass(root)
    if blocked:
        return blocked
    from datasets import load_dataset

    from kvport.config import CONFIGS, load_model_config, load_yaml
    from kvport.data.cross_family import n_content_tokens
    from kvport.transport.utf8 import tokenize_with_hf

    cfg = load_cross_family_config()
    n_docs = n_capture_docs()
    dest = _texts_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        rows = [json.loads(line) for line in dest.read_text().splitlines() if line.strip()]
        if len(rows) >= n_docs:
            return {"blocked": False, "resumed": True, "n_docs": n_docs, "written": 0}

    data = load_yaml(CONFIGS / "data" / "fineweb_edu.yaml")
    tok_t = _hf_tokenizer(TGT)
    tok_rev = load_model_config(TGT).tokenizer_revision
    ds = load_dataset(
        data["repo_id"],
        name=data["subset"],
        split="train",
        revision=str(data["revision"]),
        streaming=True,
    )
    splits = load_splits()
    ordered_ids = list(splits.train) + list(splits.selection) + list(splits.dev) + list(splits.test)
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for raw in ds:
        if len(rows) >= n_docs:
            break
        text = str(raw.get("text") or "")
        if not text:
            continue
        cut = truncate_to_receiver_bytes(text, tok_t, cfg.target_seq_len, tok_rev)
        grid_t = tokenize_with_hf(tok_t, cut, tok_rev)
        if n_content_tokens(grid_t) < cfg.target_seq_len:
            continue
        doc_id = ordered_ids[len(rows)]
        rows.append(
            {
                "index": len(rows),
                "doc_id": doc_id,
                "split": split_for_index(len(rows)),
                "sha256": _sha(cut),
                "text": cut,
            }
        )
        if len(rows) % 50 == 0:
            print(f"capture prepare {len(rows)}/{n_docs}", flush=True)
    if len(rows) < n_docs:
        raise RuntimeError(f"only {len(rows)} eligible FineWeb-Edu docs for capture")
    dest.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    _commit()
    return {
        "blocked": False,
        "resumed": False,
        "n_docs": n_docs,
        "written": len(rows),
        "elapsed_s": time.perf_counter() - t0,
        "texts_sha256": _sha(dest.read_text()),
    }


def _load_texts() -> list[dict[str, Any]]:
    _reload()
    path = _texts_path()
    if not path.exists():
        raise RuntimeError("capture texts missing; run capture_prepare first")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _strip_k(cache: Any, adapter: Any) -> Any:
    from kvport.cloud.within_family import _strip_cache_k

    return _strip_cache_k(cache, adapter)


def capture_shard(
    shard_i: int, n_shards: int = CAPTURE_SHARDS, *, root: Path | None = None
) -> dict[str, Any]:
    blocked = _require_within_family_pass(root)
    if blocked:
        return blocked
    from dataclasses import replace

    import torch

    from kvport.cache_contract.io import write_cache
    from kvport.config import load_model_config
    from kvport.model_io.base import load_hf

    texts = _load_texts()
    idxs = shard_indices(len(texts), shard_i, n_shards)
    written = 0
    skipped = 0
    t0 = time.perf_counter()
    for model_key in (SRC, TGT):
        adapter = load_hf(load_model_config(model_key), device="cuda", torch_dtype=torch.bfloat16)
        seq_len = load_cross_family_config().target_seq_len
        for i in idxs:
            row = texts[i]
            split = row["split"]
            if split != "test":
                trainer_open_prefix(features_root(), split)
            dest = _doc_path(split, model_key, i)
            if dest.with_suffix(".json").exists() and dest.with_suffix(".safetensors").exists():
                skipped += 1
                continue
            grid = adapter.tokenize(row["text"])
            if grid.token_ids.shape[-1] > seq_len:
                from kvport.cloud.within_family import _crop_grid

                grid = _crop_grid(grid, seq_len)
            with torch.no_grad():
                cache = adapter.capture(grid)
                stripped = _strip_k(cache, adapter)
            content = replace(cache, kv=stripped.cpu(), rope_applied=False)
            dest.parent.mkdir(parents=True, exist_ok=True)
            write_cache(dest, content)
            written += 1
            del cache, stripped, content
            if written % _COMMIT_EVERY == 0:
                _commit()
                print(
                    f"capture shard {shard_i} {model_key} "
                    f"written={written} skipped={skipped} i={i}",
                    flush=True,
                )
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _commit()
    return {
        "blocked": False,
        "shard": shard_i,
        "n_shards": n_shards,
        "n_docs": len(idxs),
        "written": written,
        "skipped_existing": skipped,
        "elapsed_s": time.perf_counter() - t0,
    }


def run_capture_prepare(*, root: Path | None = None) -> dict[str, Any]:
    return prepare_corpus(root=root)


def run_capture_shard(
    shard_i: int, n_shards: int = CAPTURE_SHARDS, *, root: Path | None = None
) -> dict[str, Any]:
    return capture_shard(shard_i, n_shards, root=root)


SAMPLED_Q_GAP = (
    "Sampled-Q hooks were not written: write_cache persists K/V only. "
    "Ridge/R² use gathered K/V. The capture seal does not require Q."
)


def expected_capture_paths() -> list[Path]:
    n = n_capture_docs()
    root = features_root()
    out: list[Path] = []
    for i in range(n):
        split = split_for_index(i)
        for model_key in (SRC, TGT):
            out.append(root / split / model_key / f"doc_{i:04d}")
    return out


def capture_index(*, root: Path | None = None) -> dict[str, Any]:
    """INDEX: join captures by hash. Does not mount test/ as trainer."""
    blocked = _require_within_family_pass(root)
    if blocked:
        return blocked
    _reload()
    paths = expected_capture_paths()
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for dest in paths:
        man = dest.with_suffix(".json")
        st = dest.with_suffix(".safetensors")
        if not man.exists() or not st.exists():
            missing.append(str(dest))
            continue
        payload = json.loads(man.read_text())
        rows.append(
            {
                "path": str(dest.relative_to(features_root())),
                "split": dest.parts[-3] if len(dest.parts) >= 3 else "",
                "model": dest.parts[-2] if len(dest.parts) >= 2 else "",
                "manifest_hash": payload.get("manifest_hash"),
                "kv_shape": payload.get("kv_shape"),
            }
        )
    complete = not missing
    index = {
        "task": "capture",
        "n_expected": len(paths),
        "n_present": len(rows),
        "complete": complete,
        "sampled_q": "GAP",
        "sampled_q_note": SAMPLED_Q_GAP,
        "missing": missing[:32],
        "n_missing": len(missing),
        "docs": rows,
    }
    dest = features_root() / "INDEX.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({k: v for k, v in index.items() if k != "docs"}, indent=2) + "\n")
    slim = dest.with_name("INDEX.docs.jsonl")
    slim.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))
    if complete:
        from kvport.data.seal import seal_prefix, trainer_open_prefix

        for split in ("train", "selection", "dev"):
            trainer_open_prefix(features_root(), split)
            seal_prefix(features_root() / split)
    _commit()
    index["index_path"] = str(dest)
    return index


def run_capture_finalize(*, root: Path | None = None) -> dict[str, Any]:
    return capture_index(root=root)
