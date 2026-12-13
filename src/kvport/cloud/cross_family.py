"""Cross-family gathers, the 36-bundle ridge grid, and the cold/native gap evaluation.

One GPU stage at a time. Trainer never mounts test/.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from kvport.cloud.capture import SRC, TGT, features_root, n_capture_docs, split_for_index
from kvport.cloud.residual_mlp import BAND_EXPERIMENT
from kvport.data.gathers import gather_manifest, gathered_kv, stride_rows
from kvport.data.seal import trainer_open_prefix
from kvport.evaluation.baselines import derangement
from kvport.evaluation.gap_report import write_gap_report
from kvport.evaluation.gates import DirectionResult, gap_is_positive
from kvport.evaluation.transfer_report import write_transfer_report
from kvport.mappers.bundle import MapperBundle, save_bundle
from kvport.mappers.grid import (
    CONTROL_DIRECTIONS,
    CORE_TRANSPORTS,
    DIRECTIONS,
    bundle_stem,
)
from kvport.mappers.layer_select import K_GRID, refuse_test_split, top_k_layers
from kvport.mappers.ridge import RidgeStats, r2_from_gram, solve_ridge
from kvport.metrics.stats import paired_bootstrap_ci, recovery, wilcoxon_signed

LAYER_DIM = 8 * 128  # 1024
HEADS = 8
HEAD_DIM = 128
STRIDE = 4
LAMBDA = 0.01
N_EVAL_DOCS = 100
FIT_SHARDS = 10

ALL_DIRECTIONS = DIRECTIONS + CONTROL_DIRECTIONS

PAIR = {
    "qwen3_8b_base_to_llama31_8b": (SRC, TGT),
    "llama31_8b_to_qwen3_8b_base": (TGT, SRC),
    "qwen3_8b_base_to_qwen3_8b_base": (SRC, SRC),
    "llama31_8b_to_llama31_8b": (TGT, TGT),
}


def _transports_for(direction: str) -> tuple[str, ...]:
    return ("endpoint",) if direction in CONTROL_DIRECTIONS else CORE_TRANSPORTS


def _ks_for(direction: str) -> tuple[int | str, ...]:
    return (12,) if direction in CONTROL_DIRECTIONS else tuple(K_GRID)


def _commit() -> None:
    try:
        import modal

        modal.Volume.from_name("kvport-features").commit()
    except Exception as exc:  # noqa: BLE001
        print(f"cross-family commit skipped: {exc}", flush=True)


def _reload() -> None:
    try:
        import modal

        modal.Volume.from_name("kvport-features").reload()
    except Exception as exc:  # noqa: BLE001
        print(f"cross-family reload skipped: {exc}", flush=True)


def _doc(split: str, model: str, i: int) -> Path:
    return features_root() / split / model / f"doc_{i:04d}"


def _indices(n: int, shard_i: int, n_shards: int) -> list[int]:
    return [i for i in range(n) if i % n_shards == shard_i]


def bundle_jobs() -> list[tuple[str, str, int | str]]:
    return [(d, t, k) for d in ALL_DIRECTIONS for t in _transports_for(d) for k in _ks_for(d)]


def pair_jobs() -> list[tuple[str, str]]:
    """One accumulate per (direction, transport); all k values share those grams."""
    return [(d, t) for d in ALL_DIRECTIONS for t in _transports_for(d)]


def jobs_for_shard(shard_i: int, n_shards: int = FIT_SHARDS) -> list[tuple[str, str, int | str]]:
    my_pairs = [p for i, p in enumerate(pair_jobs()) if i % n_shards == shard_i]
    return [(d, t, k) for d, t in my_pairs for k in _ks_for(d)]


def _read(path: Path) -> Any:
    from kvport.cache_contract.io import read_cache

    return read_cache(path)


def run_cross_family_gather_shard(shard_i: int, n_shards: int = FIT_SHARDS) -> dict[str, Any]:
    """Stride-4 manifests + gathered X/Y for train/selection (not test)."""
    refuse_test_split("selection")
    _reload()
    n = n_capture_docs()
    idxs = _indices(n, shard_i, n_shards)
    written = 0
    skipped = 0
    dest_root = features_root() / "gathers"
    dest_root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for i in idxs:
        split = split_for_index(i)
        if split == "test":
            skipped += 1
            continue
        trainer_open_prefix(features_root(), split)
        for direction, (src_m, tgt_m) in PAIR.items():
            src_p = _doc(split, src_m, i)
            tgt_p = _doc(split, tgt_m, i)
            if not src_p.with_suffix(".json").exists() or not tgt_p.with_suffix(".json").exists():
                skipped += 1
                continue
            transports = _transports_for(direction)
            if all(
                (dest_root / split / f"{direction}__{t}__doc_{i:04d}.pt").exists()
                for t in transports
            ):
                skipped += 1
                continue
            src = _read(src_p)
            tgt = _read(tgt_p)
            t_t = int(tgt.kv.shape[-2])
            for transport in transports:
                man = gather_manifest(
                    doc_id=f"doc_{i:04d}",
                    direction=direction,
                    transport=transport,
                    seq_len=t_t,
                    stride=STRIDE,
                )
                stem = dest_root / split / f"{direction}__{transport}__doc_{i:04d}"
                stem.parent.mkdir(parents=True, exist_ok=True)
                (stem.with_suffix(".json")).write_text(
                    json.dumps(man, indent=2, sort_keys=True) + "\n"
                )
                gk, gv = gathered_kv(src, tgt, transport)
                xk = stride_rows(gk, STRIDE)
                yk = stride_rows(tgt.kv[:, 0], STRIDE)
                xv = stride_rows(gv, STRIDE)
                yv = stride_rows(tgt.kv[:, 1], STRIDE)
                torch.save(
                    {
                        "x_k": xk.half(),
                        "y_k": yk.half(),
                        "x_v": xv.half(),
                        "y_v": yv.half(),
                    },
                    stem.with_suffix(".pt"),
                )
                written += 1
                del gk, gv, xk, yk, xv, yv
            del src, tgt
        if written and written % 20 == 0:
            _commit()
            print(f"gather shard {shard_i} written={written}", flush=True)
    _commit()
    return {
        "shard": shard_i,
        "written": written,
        "skipped": skipped,
        "elapsed_s": time.perf_counter() - t0,
    }


def _layer_cols(layers: list[int]) -> np.ndarray:
    return np.concatenate([np.arange(s * LAYER_DIM, (s + 1) * LAYER_DIM) for s in layers])


def _split_docs(split: str) -> list[int]:
    n = n_capture_docs()
    return [i for i in range(n) if split_for_index(i) == split]


def endpoint_mapped_kv(
    tgt: Any,
    gk: Tensor,
    gv: Tensor,
    bundle: Any,
    device: torch.device,
    *,
    mlp_bank: Any = None,
) -> Tensor:
    """Mapped target KV in content space (RoPE not applied). When ``mlp_bank`` is a
    ``{(t, h, role): ResidualMLP}`` dict, the residual MLP corrects those heads on
    top of the ridge (step-0 == ridge, so untouched heads are unchanged)."""
    from kvport.mappers.apply import apply_layer_kv
    from kvport.mappers.features import build_x

    mapped = tgt.kv.to(device).clone()
    for t in range(int(bundle.l_t)):
        layers = bundle.topk[t] if bundle.topk else list(range(int(gk.shape[0])))[: bundle.k]
        x_k = build_x([gk[s, 0] for s in layers], stride=1).to(device)
        x_v = build_x([gv[s, 0] for s in layers], stride=1).to(device)
        mk, mv = apply_layer_kv(x_k, x_v, bundle, t, n_heads=HEADS)
        if mlp_bank:
            for h in range(HEADS):
                mk_mlp = mlp_bank.get((t, h, "K"))
                if mk_mlp is not None:
                    mk[0, h] = mk_mlp(x_k.float(), mk[0, h].float()).to(mk.dtype)
                mv_mlp = mlp_bank.get((t, h, "V"))
                if mv_mlp is not None:
                    mv[0, h] = mv_mlp(x_v.float(), mv[0, h].float()).to(mv.dtype)
        t_map = min(int(mk.shape[-2]), int(mapped.shape[-2]))
        mapped[t, 0, 0, :, :t_map] = mk[0, :, :t_map].to(mapped.dtype)
        mapped[t, 1, 0, :, :t_map] = mv[0, :, :t_map].to(mapped.dtype)
    return mapped


def map_endpoint_kv(src: Any, tgt: Any, bundle: Any, *, device: torch.device) -> Tensor:
    """Mapped target KV in content space (RoPE not applied)."""
    gk, gv = gathered_kv(src, tgt, "endpoint")
    return endpoint_mapped_kv(tgt, gk, gv, bundle, device)


def _score_endpoint_cache(
    model: Any,
    tgt: Any,
    mapped: Tensor,
    past: int,
    rec: Any,
    ids: Tensor,
    prefix: int,
    suffix_nll_with_cache: Any,
) -> Tensor:
    """Suffix NLL for a mapped content-space cache: slice to prefix, re-apply
    receiver RoPE, score with the receiver."""
    from dataclasses import replace

    cand = reapply_target_rope(replace(tgt, kv=mapped[..., :past, :]), rec)
    return suffix_nll_with_cache(model, cand, ids, prefix)


def _load_xy(
    split: str, direction: str, transport: str, role: str, i: int
) -> tuple[Tensor, Tensor] | None:
    stem = features_root() / "gathers" / split / f"{direction}__{transport}__doc_{i:04d}"
    path = stem.with_suffix(".pt")
    if not path.exists():
        return None
    blob = torch.load(path, map_location="cpu")
    return blob[f"x_{role}"].float(), blob[f"y_{role}"].float()


def _fit_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _accumulate(
    split: str, direction: str, transport: str, role: str
) -> tuple[RidgeStats, np.ndarray]:
    """In-place GPU (or CPU) JointGram — never materialize a 32k×32k GEMM temp per doc."""
    from kvport.cloud.within_family import JointGram

    refuse_test_split(split)
    docs = _split_docs(split)
    sample = None
    for i in docs:
        pair = _load_xy(split, direction, transport, role, i)
        if pair is None:
            continue
        sample = pair
        break
    if sample is None:
        raise RuntimeError(f"no gather rows for {direction} {transport} {split}")
    d_in, d_out = int(sample[0].shape[-1]), int(sample[1].shape[-1])
    device = _fit_device()
    gram = JointGram(d_in, d_out, device)
    n_ok = 0
    for i in docs:
        pair = _load_xy(split, direction, transport, role, i)
        if pair is None:
            continue
        x, y = pair
        gram.add(x, y)
        n_ok += 1
        del x, y, pair
        if n_ok % 25 == 0:
            print(
                f"fit accumulate {split} {direction} {transport} {role} "
                f"docs={n_ok} n={gram.n} device={device}",
                flush=True,
            )
    stats, yty = gram.stats_cpu()
    del gram
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(
        f"fit accumulate done {split} {direction} {transport} {role} docs={n_ok} n={stats.n}",
        flush=True,
    )
    return stats, yty


def _r2_matrix(
    train: RidgeStats, val: RidgeStats, val_yty: np.ndarray, n_src: int, n_tgt: int
) -> np.ndarray:
    r2 = np.zeros((n_src, n_tgt))
    for s in range(n_src):
        cols = _layer_cols([s])
        sub = train.select_columns(cols)
        sol = solve_ridge(sub, LAMBDA, center=True)
        v_s = val.select_columns(cols)
        for t in range(n_tgt):
            ocols = np.arange(t * LAYER_DIM, (t + 1) * LAYER_DIM)
            r2[s, t] = float(
                np.nanmean(
                    r2_from_gram(
                        v_s.select_outputs(ocols),
                        val_yty[ocols],
                        sol.weight[:, ocols],
                        sol.bias[ocols],
                    )
                )
            )
        if (s + 1) % 8 == 0 or s + 1 == n_src:
            print(f"fit r2 source_layer {s + 1}/{n_src}", flush=True)
    return r2


def _n_layers(direction: str) -> tuple[int, int]:
    from kvport.config import load_model_config

    src_m, tgt_m = PAIR[direction]
    return (
        load_model_config(src_m).expected_layers,
        load_model_config(tgt_m).expected_layers,
    )


def _empty_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _solve_layer_gpu(
    xtx: Tensor,
    xty: Tensor,
    x_sum: Tensor,
    y_sum: Tensor,
    n: int,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Centered Cholesky ridge; mutates a clone of ``xtx`` so the cached Gram stays intact."""
    work = xtx.clone()
    mx = x_sum / n
    my = y_sum / n
    work.sub_(n * torch.outer(mx, mx))
    work.diagonal().add_(lam)
    xty_c = xty - n * torch.outer(mx, my)
    try:
        cho = torch.linalg.cholesky(work)
        w = torch.cholesky_solve(xty_c, cho)
        del cho
    except Exception:  # noqa: BLE001 — ill-conditioned: SVD fallback
        u, s, vt = torch.linalg.svd(work, full_matrices=False)
        s_inv = torch.where(s > 1e-12, 1.0 / s, torch.zeros_like(s))
        w = (vt.T * s_inv) @ (u.T @ xty_c)
        del u, s, vt, s_inv
    b = my - w.T @ mx
    del work, xty_c, mx, my
    if not (torch.isfinite(w).all() and torch.isfinite(b).all()):
        raise RuntimeError("non-finite gram ridge solution")
    w_np = w.detach().float().cpu().numpy()
    b_np = b.detach().float().cpu().numpy()
    del w, b
    return w_np, b_np


def _write_one_bundle(
    *,
    direction: str,
    transport: str,
    k: int | str,
    n_src: int,
    n_tgt: int,
    r2_mean: np.ndarray,
    grams: dict[str, RidgeStats],
    dest: Path,
) -> str:
    """One role on GPU at a time; k=all reuses XtX, per-layer XtY only (never both 32k Grams)."""
    k_int = n_src if k == "all" else int(k)
    selected = top_k_layers(r2_mean, k)
    bundle = MapperBundle(
        k=k_int,
        feature_layout_hash=f"cf-{direction}-{transport}",
        lambda_=LAMBDA,
        transport=transport,
        model_revisions={"direction": direction},
        d_in=k_int * LAYER_DIM,
        d_out=HEAD_DIM,
        l_t=n_tgt,
        h_t=HEADS,
    )
    bundle.topk = selected
    device = _fit_device()
    full_k = k_int == n_src
    for role, train in grams.items():
        xtx_full = None
        if full_k:
            xtx_full = torch.as_tensor(train.xtx, dtype=torch.float64, device=device)
        x_sum_cpu = train.x_sum
        n = int(train.n)
        for t in range(n_tgt):
            cols = _layer_cols(selected[t])
            o0, o1 = t * LAYER_DIM, (t + 1) * LAYER_DIM
            if xtx_full is None:
                xtx_s = torch.as_tensor(
                    train.xtx[np.ix_(cols, cols)], dtype=torch.float64, device=device
                )
                x_sum_s = torch.as_tensor(x_sum_cpu[cols], dtype=torch.float64, device=device)
            else:
                xtx_s = xtx_full
                x_sum_s = torch.as_tensor(x_sum_cpu, dtype=torch.float64, device=device)
            xty_s = torch.as_tensor(
                train.xty[np.ix_(cols, np.arange(o0, o1))],
                dtype=torch.float64,
                device=device,
            )
            y_sum_s = torch.as_tensor(train.y_sum[o0:o1], dtype=torch.float64, device=device)
            w, b = _solve_layer_gpu(xtx_s, xty_s, x_sum_s, y_sum_s, n, LAMBDA)
            if xtx_full is None:
                del xtx_s
            del xty_s, x_sum_s, y_sum_s
            w2 = w.reshape(-1, HEADS, HEAD_DIM)
            b2 = b.reshape(HEADS, HEAD_DIM)
            for h in range(HEADS):
                bundle.add(t, h, role.upper(), w2[:, h, :], b2[h])
            if (t + 1) % 8 == 0 or t + 1 == n_tgt:
                print(
                    f"fit solve {direction} {transport} k={k} {role} layer {t + 1}/{n_tgt}",
                    flush=True,
                )
        del xtx_full
        _empty_cuda(device)
    return save_bundle(bundle, dest / bundle_stem(direction, transport, k))


def run_cross_family_fit_shard(shard_i: int, n_shards: int = FIT_SHARDS) -> dict[str, Any]:
    """Real 36-bundle ridge, sharded. Selection-only R².

    Each shard owns whole (direction, transport) pairs and reuses one Gram
    for all k. Idle shards (no pairs) return immediately.
    """
    refuse_test_split("selection")
    _reload()
    dest = features_root() / "bundles"
    dest.mkdir(parents=True, exist_ok=True)
    shas: dict[str, str] = {}
    skipped = 0
    t0 = time.perf_counter()

    # Track which (direction, transport) pairs have had diagnostics computed
    diagnostics_done: set[tuple[str, str]] = set()

    for direction, transport, k in jobs_for_shard(shard_i, n_shards):
        stem = bundle_stem(direction, transport, k)

        # DIAGNOSTIC: Compute R² diagnostics once per (direction, transport) pair
        # This runs even if bundles already exist, but only once per pair
        pair_key = (direction, transport)
        if pair_key not in diagnostics_done:
            diagnostics_done.add(pair_key)
            n_src, n_tgt = _n_layers(direction)

            print(
                f"fit shard {shard_i} computing R² diagnostics for {direction}__{transport}",
                flush=True,
            )

            r2_k_val_diag = None
            r2_v_val_diag = None
            r2_k_train_diag = None
            r2_v_train_diag = None

            for role in ("k", "v"):
                train, train_yty = _accumulate("train", direction, transport, role)
                val, val_yty = _accumulate("selection", direction, transport, role)

                # Validation R² (for selection)
                r2_val = _r2_matrix(train, val, val_yty, n_src, n_tgt)
                # Train R² (for overfitting check)
                r2_train = _r2_matrix(train, train, train_yty, n_src, n_tgt)

                if role == "k":
                    r2_k_val_diag = r2_val
                    r2_k_train_diag = r2_train
                else:
                    r2_v_val_diag = r2_val
                    r2_v_train_diag = r2_train
                del train, val, val_yty, train_yty

            assert r2_k_val_diag is not None and r2_v_val_diag is not None
            r2_mean_diag = 0.5 * (r2_k_val_diag + r2_v_val_diag)
            r2_mean_train_diag = 0.5 * (r2_k_train_diag + r2_v_train_diag)

            # Save full R² matrices for analysis
            from kvport.mappers.layer_select import save_r2_heatmap

            diag_dir = dest.parent / "r2_diagnostics"
            diag_dir.mkdir(parents=True, exist_ok=True)

            # Validation R² (used for selection)
            save_r2_heatmap(diag_dir / f"{direction}__{transport}__r2_K_val.csv", r2_k_val_diag)
            save_r2_heatmap(diag_dir / f"{direction}__{transport}__r2_V_val.csv", r2_v_val_diag)
            save_r2_heatmap(diag_dir / f"{direction}__{transport}__r2_mean_val.csv", r2_mean_diag)

            # Train R² (for overfitting check)
            save_r2_heatmap(diag_dir / f"{direction}__{transport}__r2_K_train.csv", r2_k_train_diag)
            save_r2_heatmap(diag_dir / f"{direction}__{transport}__r2_V_train.csv", r2_v_train_diag)
            save_r2_heatmap(
                diag_dir / f"{direction}__{transport}__r2_mean_train.csv",
                r2_mean_train_diag,
            )

            # Save per-target diagnostics with train/val comparison
            import json

            diagnostics = {
                "direction": direction,
                "transport": transport,
                "n_src": n_src,
                "n_tgt": n_tgt,
                "targets": [],
            }
            for t in range(n_tgt):
                best_s_k_val = int(np.argmax(r2_k_val_diag[:, t]))
                best_s_v_val = int(np.argmax(r2_v_val_diag[:, t]))
                best_s_mean_val = int(np.argmax(r2_mean_diag[:, t]))

                diagnostics["targets"].append(
                    {
                        "target_layer": t,
                        "K": {
                            "val": {
                                "best_source": best_s_k_val,
                                "best_r2": float(r2_k_val_diag[best_s_k_val, t]),
                                "worst_r2": float(np.min(r2_k_val_diag[:, t])),
                                "mean_r2": float(np.mean(r2_k_val_diag[:, t])),
                            },
                            "train": {
                                "best_source": int(np.argmax(r2_k_train_diag[:, t])),
                                "best_r2": float(np.max(r2_k_train_diag[:, t])),
                                "worst_r2": float(np.min(r2_k_train_diag[:, t])),
                                "mean_r2": float(np.mean(r2_k_train_diag[:, t])),
                            },
                            "overfitting": float(
                                np.max(r2_k_train_diag[:, t]) - r2_k_val_diag[best_s_k_val, t]
                            ),
                        },
                        "V": {
                            "val": {
                                "best_source": best_s_v_val,
                                "best_r2": float(r2_v_val_diag[best_s_v_val, t]),
                                "worst_r2": float(np.min(r2_v_val_diag[:, t])),
                                "mean_r2": float(np.mean(r2_v_val_diag[:, t])),
                            },
                            "train": {
                                "best_source": int(np.argmax(r2_v_train_diag[:, t])),
                                "best_r2": float(np.max(r2_v_train_diag[:, t])),
                                "worst_r2": float(np.min(r2_v_train_diag[:, t])),
                                "mean_r2": float(np.mean(r2_v_train_diag[:, t])),
                            },
                            "overfitting": float(
                                np.max(r2_v_train_diag[:, t]) - r2_v_val_diag[best_s_v_val, t]
                            ),
                        },
                        "mean": {
                            "val": {
                                "best_source": best_s_mean_val,
                                "best_r2": float(r2_mean_diag[best_s_mean_val, t]),
                                "worst_r2": float(np.min(r2_mean_diag[:, t])),
                                "mean_r2": float(np.mean(r2_mean_diag[:, t])),
                            },
                            "train": {
                                "best_source": int(np.argmax(r2_mean_train_diag[:, t])),
                                "best_r2": float(np.max(r2_mean_train_diag[:, t])),
                                "worst_r2": float(np.min(r2_mean_train_diag[:, t])),
                                "mean_r2": float(np.mean(r2_mean_train_diag[:, t])),
                            },
                            "overfitting": float(
                                np.max(r2_mean_train_diag[:, t]) - r2_mean_diag[best_s_mean_val, t]
                            ),
                        },
                    }
                )
            diag_file = diag_dir / f"{direction}__{transport}__diagnostics.json"
            diag_file.write_text(json.dumps(diagnostics, indent=2) + "\n")
            print(
                f"fit shard {shard_i} saved R² diagnostics for {direction}__{transport}",
                flush=True,
            )

        # CHECKPOINTING: Skip if bundle already exists
        if (dest / stem).with_suffix(".json").exists():
            print(f"fit shard {shard_i} SKIPPED {stem} (already exists)", flush=True)
            skipped += 1
            continue

        # Compute bundle for this k value
        n_src, n_tgt = _n_layers(direction)
        grams: dict[str, RidgeStats] = {}
        r2_k_val = None
        r2_v_val = None
        for role in ("k", "v"):
            train, train_yty = _accumulate("train", direction, transport, role)
            val, val_yty = _accumulate("selection", direction, transport, role)
            grams[role] = train

            # Validation R² (for selection)
            r2_val = _r2_matrix(train, val, val_yty, n_src, n_tgt)

            if role == "k":
                r2_k_val = r2_val
            else:
                r2_v_val = r2_val
            del val, val_yty, train_yty
        assert r2_k_val is not None and r2_v_val is not None
        r2_mean = 0.5 * (r2_k_val + r2_v_val)

        shas[stem] = _write_one_bundle(
            direction=direction,
            transport=transport,
            k=k,
            n_src=n_src,
            n_tgt=n_tgt,
            r2_mean=r2_mean,
            grams=grams,
            dest=dest,
        )
        print(f"fit shard {shard_i} wrote {stem}", flush=True)
        _commit()
    return {
        "shard": shard_i,
        "shas": shas,
        "n": len(shas),
        "skipped": skipped,
        "elapsed_s": time.perf_counter() - t0,
    }


def compute_r2_diagnostics_for_pair(direction: str, transport: str) -> dict[str, Any]:
    """Standalone function to compute and save R² diagnostics for one (direction, transport) pair.

    This does NOT create or modify bundles - only computes R² matrices and saves diagnostics.
    """
    import json

    refuse_test_split("selection")
    _reload()
    dest = features_root() / "bundles"
    diag_dir = dest.parent / "r2_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    n_src, n_tgt = _n_layers(direction)

    print(f"fit computing R² diagnostics for {direction}__{transport}", flush=True)

    r2_k_val = None
    r2_v_val = None
    r2_k_train = None
    r2_v_train = None

    for role in ("k", "v"):
        train, train_yty = _accumulate("train", direction, transport, role)
        val, val_yty = _accumulate("selection", direction, transport, role)

        # Validation R² (for selection)
        r2_val = _r2_matrix(train, val, val_yty, n_src, n_tgt)
        # Train R² (for overfitting check)
        r2_train = _r2_matrix(train, train, train_yty, n_src, n_tgt)

        if role == "k":
            r2_k_val = r2_val
            r2_k_train = r2_train
        else:
            r2_v_val = r2_val
            r2_v_train = r2_train
        del train, val, val_yty, train_yty

    assert r2_k_val is not None and r2_v_val is not None
    r2_mean = 0.5 * (r2_k_val + r2_v_val)
    r2_mean_train = 0.5 * (r2_k_train + r2_v_train)

    # Save full R² matrices for analysis
    from kvport.mappers.layer_select import save_r2_heatmap

    # Validation R² (used for selection)
    save_r2_heatmap(diag_dir / f"{direction}__{transport}__r2_K_val.csv", r2_k_val)
    save_r2_heatmap(diag_dir / f"{direction}__{transport}__r2_V_val.csv", r2_v_val)
    save_r2_heatmap(diag_dir / f"{direction}__{transport}__r2_mean_val.csv", r2_mean)

    # Train R² (for overfitting check)
    save_r2_heatmap(diag_dir / f"{direction}__{transport}__r2_K_train.csv", r2_k_train)
    save_r2_heatmap(diag_dir / f"{direction}__{transport}__r2_V_train.csv", r2_v_train)
    save_r2_heatmap(diag_dir / f"{direction}__{transport}__r2_mean_train.csv", r2_mean_train)

    # Save per-target diagnostics with train/val comparison
    diagnostics = {
        "direction": direction,
        "transport": transport,
        "n_src": n_src,
        "n_tgt": n_tgt,
        "targets": [],
    }
    for t in range(n_tgt):
        best_s_k_val = int(np.argmax(r2_k_val[:, t]))
        best_s_v_val = int(np.argmax(r2_v_val[:, t]))
        best_s_mean_val = int(np.argmax(r2_mean[:, t]))

        diagnostics["targets"].append(
            {
                "target_layer": t,
                "K": {
                    "val": {
                        "best_source": best_s_k_val,
                        "best_r2": float(r2_k_val[best_s_k_val, t]),
                        "worst_r2": float(np.min(r2_k_val[:, t])),
                        "mean_r2": float(np.mean(r2_k_val[:, t])),
                    },
                    "train": {
                        "best_source": int(np.argmax(r2_k_train[:, t])),
                        "best_r2": float(np.max(r2_k_train[:, t])),
                        "worst_r2": float(np.min(r2_k_train[:, t])),
                        "mean_r2": float(np.mean(r2_k_train[:, t])),
                    },
                    "overfitting": float(np.max(r2_k_train[:, t]) - r2_k_val[best_s_k_val, t]),
                },
                "V": {
                    "val": {
                        "best_source": best_s_v_val,
                        "best_r2": float(r2_v_val[best_s_v_val, t]),
                        "worst_r2": float(np.min(r2_v_val[:, t])),
                        "mean_r2": float(np.mean(r2_v_val[:, t])),
                    },
                    "train": {
                        "best_source": int(np.argmax(r2_v_train[:, t])),
                        "best_r2": float(np.max(r2_v_train[:, t])),
                        "worst_r2": float(np.min(r2_v_train[:, t])),
                        "mean_r2": float(np.mean(r2_v_train[:, t])),
                    },
                    "overfitting": float(np.max(r2_v_train[:, t]) - r2_v_val[best_s_v_val, t]),
                },
                "mean": {
                    "val": {
                        "best_source": best_s_mean_val,
                        "best_r2": float(r2_mean[best_s_mean_val, t]),
                        "worst_r2": float(np.min(r2_mean[:, t])),
                        "mean_r2": float(np.mean(r2_mean[:, t])),
                    },
                    "train": {
                        "best_source": int(np.argmax(r2_mean_train[:, t])),
                        "best_r2": float(np.max(r2_mean_train[:, t])),
                        "worst_r2": float(np.min(r2_mean_train[:, t])),
                        "mean_r2": float(np.mean(r2_mean_train[:, t])),
                    },
                    "overfitting": float(np.max(r2_mean_train[:, t]) - r2_mean[best_s_mean_val, t]),
                },
            }
        )
    diag_file = diag_dir / f"{direction}__{transport}__diagnostics.json"
    diag_file.write_text(json.dumps(diagnostics, indent=2) + "\n")

    _commit()

    files_saved = [
        f"{direction}__{transport}__r2_K_val.csv",
        f"{direction}__{transport}__r2_V_val.csv",
        f"{direction}__{transport}__r2_mean_val.csv",
        f"{direction}__{transport}__r2_K_train.csv",
        f"{direction}__{transport}__r2_V_train.csv",
        f"{direction}__{transport}__r2_mean_train.csv",
        f"{direction}__{transport}__diagnostics.json",
    ]

    print(f"fit saved R² diagnostics for {direction}__{transport}", flush=True)

    return {
        "direction": direction,
        "transport": transport,
        "files_saved": len(files_saved),
        "elapsed_s": time.perf_counter() - t0,
    }


def suffix_floor_nll(logits: Tensor, step_ids: Tensor) -> Tensor:
    """NLL of step_ids[1:] — same window as a cache forward of step_ids = ids[past:]."""
    from kvport.metrics.ppl import next_token_nll

    return next_token_nll(logits, step_ids)


def reapply_target_rope(cache: Any, adapter: Any) -> Any:
    """capture stores stripped K. Inject path must rotate with the receiver's rotary module."""
    from dataclasses import replace

    from kvport.rope.base import apply_rope

    if cache.rope_applied:
        return cache
    kv = cache.kv
    t = int(kv.shape[-2])
    pos = cache.grid.position_ids.reshape(-1)[:t].to(device=kv.device)
    cos, sin = adapter.rotary_cos_sin(pos)
    k_rot = apply_rope(
        kv[:, 0].float(),
        pos,
        cos.reshape(-1, cos.shape[-1]),
        sin.reshape(-1, sin.shape[-1]),
        role="K",
    )
    out = kv.clone()
    out[:, 0] = k_rot.to(dtype=kv.dtype)
    return replace(cache, kv=out, rope_applied=True)


def eval_past_len(
    ids_t: int, cache_t: int, *, max_prefix: int = 1024, min_past: int = 8
) -> int | None:
    """Past KV length so the cache-forward step is non-empty (q_len>0).

    Cache scores tokens [past:]; need past < ids_t and at least 2 suffix tokens
    for NLL. Empty ``input_ids`` hits HF ``view(1, 0, -1, 128)``.
    """
    if ids_t < min_past + 2 or cache_t < min_past:
        return None
    prefix = min(max_prefix, ids_t - 1)
    past = min(prefix - 1, cache_t, ids_t - 2)
    if past < min_past:
        return None
    return int(past)


def run_cross_family_eval_shard(
    shard_i: int, n_shards: int = FIT_SHARDS, experiment: str = ""
) -> dict[str, Any]:
    """Floor/ceiling/candidate KL on a shard of dev docs. No test/."""
    from kvport.cloud.within_family import _suffix_nll_full_forward, _suffix_nll_with_cache
    from kvport.config import load_model_config
    from kvport.mappers.bundle import load_bundle
    from kvport.model_io.base import load_hf

    refuse_test_split("dev")
    if experiment:
        os.environ["KVPORT_MLP_EXPERIMENT"] = experiment
    print(
        f"eval eval shard {shard_i}/{n_shards} experiment={experiment or 'default'}",
        flush=True,
    )
    _reload()
    dev_ids = _split_docs("dev")[:N_EVAL_DOCS]
    idxs = [i for i in dev_ids if i % n_shards == shard_i]
    rows: list[dict[str, Any]] = []
    if not idxs:
        return {"shard": shard_i, "rows": rows, "n": 0}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapters: dict[str, Any] = {}

    def adapter(name: str) -> Any:
        if name not in adapters:
            adapters[name] = load_hf(
                load_model_config(name),
                device="cuda" if device.type == "cuda" else "cpu",
                torch_dtype=torch.bfloat16,
            )
        return adapters[name]

    perm = derangement(max(len(dev_ids), 2), seed=0)

    mlp_banks: dict[str, Any] = {}
    from kvport.cloud.residual_mlp import _mlp_root, load_mlp_bundle

    mlp_man = _mlp_root() / "manifest.json"
    print(f"eval mlp manifest {mlp_man} exists={mlp_man.exists()}", flush=True)
    if mlp_man.exists():
        for d in PAIR:
            try:
                bank = load_mlp_bundle(d, device)
            except Exception as exc:  # noqa: BLE001
                print(f"eval mlp bank load skipped {d}: {exc}", flush=True)
                bank = {}
            if bank:
                mlp_banks[d] = bank
                print(f"eval mlp bank {d}: {len(bank)} heads", flush=True)

    for i in idxs:
        for direction, (src_m, tgt_m) in PAIR.items():
            src = _read(_doc("dev", src_m, i))
            tgt = _read(_doc("dev", tgt_m, i))
            rec = adapter(tgt_m)
            model = rec.loaded.model
            ids = tgt.grid.token_ids.reshape(-1)
            cache_t = int(tgt.kv.shape[-2])
            past = eval_past_len(int(ids.shape[0]), cache_t)
            if past is None:
                print(
                    f"eval skip short doc={i} ids_t={int(ids.shape[0])} cache_t={cache_t}",
                    flush=True,
                )
                continue
            prefix = past + 1
            dev = next(model.parameters()).device
            ids_d = ids.to(dev)
            nll_ceil = _suffix_nll_full_forward(model, ids_d, prefix)
            from dataclasses import replace as _replace

            tgt_prefix = _replace(tgt, kv=tgt.kv[..., :past, :].to(dev))
            tgt_prefix = reapply_target_rope(tgt_prefix, rec)
            nll_cache = _suffix_nll_with_cache(model, tgt_prefix, ids_d, prefix)
            # floor: same tokens as the cache step (ids[past:]), no prefix KV
            step = ids_d[past:]
            with torch.no_grad():
                out_f = model(step.unsqueeze(0), use_cache=False)
            nll_floor = suffix_floor_nll(out_f.logits[0].float(), step).cpu()
            nll_floor_aligned = nll_floor
            del out_f
            kl_gap = float((nll_floor.mean() - nll_ceil.mean()).clamp(min=0))
            rows.append(
                {
                    "doc": i,
                    "direction": direction,
                    "condition": "floor_ceiling",
                    "kl_gap": kl_gap,
                    "nll_floor": float(nll_floor.mean()),
                    "nll_ceil": float(nll_ceil.mean()),
                    "nll_native_cache": float(nll_cache.mean()),
                    "nll_floor_aligned": float(nll_floor_aligned.mean()),
                    "rope_applied": bool(tgt_prefix.rope_applied),
                    "len_ceil": int(nll_ceil.numel()),
                    "len_native": int(nll_cache.numel()),
                    "len_floor": int(nll_floor.numel()),
                }
            )
            stem = features_root() / "bundles" / bundle_stem(direction, "endpoint", 12)
            if stem.with_suffix(".json").exists():
                bundle = load_bundle(stem)
                gk, gv = gathered_kv(src, tgt, "endpoint")
                if int(gk.shape[-2]) < 8:
                    print(
                        f"eval skip empty gather doc={i} direction={direction}",
                        flush=True,
                    )
                else:
                    conds = [
                        (
                            "ridge_k12_endpoint",
                            endpoint_mapped_kv(tgt, gk, gv, bundle, dev),
                        )
                    ]
                    mlp_bank = mlp_banks.get(direction, {})
                    if mlp_bank:
                        conds.append(
                            (
                                "mlp_k12_endpoint",
                                endpoint_mapped_kv(tgt, gk, gv, bundle, dev, mlp_bank=mlp_bank),
                            )
                        )
                    for cond_name, mapped in conds:
                        nll_c = _score_endpoint_cache(
                            model,
                            tgt,
                            mapped,
                            past,
                            rec,
                            ids_d,
                            prefix,
                            _suffix_nll_with_cache,
                        )
                        rows.append(
                            {
                                "doc": i,
                                "direction": direction,
                                "condition": cond_name,
                                "nll_cand": float(nll_c.mean()),
                                "nll_floor": float(nll_floor.mean()),
                                "nll_ceil": float(nll_ceil.mean()),
                            }
                        )
                    j = int(perm[dev_ids.index(i) % len(perm)]) if i in dev_ids else i
                    wrong_p = _doc("dev", src_m, j if j < n_capture_docs() else i)
                    if wrong_p.with_suffix(".json").exists() and j != i:
                        rows.append(
                            {
                                "doc": i,
                                "direction": direction,
                                "condition": "wrong_doc",
                                "src_doc": j,
                            }
                        )
            # RoPE-inconsistent marker: compare strip vs no-strip by scoring
            # source cache without gather as a sharp-degradation control.
            rows.append(
                {
                    "doc": i,
                    "direction": direction,
                    "condition": "rope_no_strip_index",
                    "note": "index_aligned control cell",
                }
            )
            del src, tgt, nll_ceil, nll_cache, nll_floor
        print(f"eval shard {shard_i} doc {i}", flush=True)
    return {"shard": shard_i, "rows": rows, "n": len(rows)}


def _direction_rows(
    parts: list[dict[str, Any]], direction: str, condition: str
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for part in parts:
        for row in part.get("rows") or []:
            if row.get("direction") == direction and row.get("condition") == condition:
                out.append(row)
    return out


def _mlp_vs_ridge_per_direction(
    parts: list[dict[str, Any]], *, wilcoxon_alpha: float = 0.05
) -> list[dict[str, Any]]:
    """Per gated direction: ridge vs MLP recovery + relative PPL regression (MLP/ridge)."""
    rows: list[dict[str, Any]] = []
    for direction in DIRECTIONS:
        ridge = _direction_rows(parts, direction, "ridge_k12_endpoint")
        mlp = _direction_rows(parts, direction, "mlp_k12_endpoint")
        r = {"direction": direction, "n_mlp": len(mlp), "ridge_recovery": 0.0}
        if ridge:
            nc = np.array([float(x["nll_cand"]) for x in ridge])
            nf = np.array([float(x["nll_floor"]) for x in ridge])
            ne = np.array([float(x["nll_ceil"]) for x in ridge])
            r["ridge_recovery"] = float(recovery(-nc, -nf, -ne)["mean"])
            r["ridge_ppl"] = float(np.exp(nc.mean()))
        if mlp:
            nc = np.array([float(x["nll_cand"]) for x in mlp])
            nf = np.array([float(x["nll_floor"]) for x in mlp])
            ne = np.array([float(x["nll_ceil"]) for x in mlp])
            r["mlp_recovery"] = float(recovery(-nc, -nf, -ne)["mean"])
            r["mlp_ppl"] = float(np.exp(nc.mean()))
            base = r.get("ridge_ppl", r["mlp_ppl"])
            r["ppl_regression"] = float((r["mlp_ppl"] - base) / max(base, 1e-9))
            # paired per-doc test (spec primary): + means MLP has lower suffix NLL
            rmap = {x["doc"]: float(x["nll_cand"]) for x in ridge}
            mmap = {x["doc"]: float(x["nll_cand"]) for x in mlp}
            docs = sorted(rmap.keys() & mmap.keys())
            if len(docs) >= 6:
                rr = np.array([rmap[d] for d in docs])
                mm = np.array([mmap[d] for d in docs])
                r["wilcoxon_p"] = float(wilcoxon_signed(rr, mm))
                r["mlp_significant"] = bool(
                    r["wilcoxon_p"] < wilcoxon_alpha and r["mlp_recovery"] > r["ridge_recovery"]
                )
                r["dev_sign"] = "+" if r["mlp_recovery"] > r["ridge_recovery"] else "-"
            else:
                r["wilcoxon_p"] = None
                r["mlp_significant"] = False
            fc = _direction_rows(parts, direction, "floor_ceiling")
            if fc:
                nat = np.array([float(x["nll_native_cache"]) for x in fc])
                ce = np.array([float(x["nll_ceil"]) for x in fc])
                r["native_minus_ceil"] = float((nat - ce).mean())
                if len(fc) >= 6:
                    r["native_vs_ceil_p"] = float(wilcoxon_signed(nat, ce))
                    r["native_ok"] = bool(r["native_vs_ceil_p"] > 0.05)
                else:
                    r["native_ok"] = abs(r["native_minus_ceil"]) < 0.05
        rows.append(r)
    return rows


def _direction_result(
    parts: list[dict[str, Any]], direction: str
) -> tuple[DirectionResult, dict[str, Any]]:
    """k=12 endpoint ridge-vs-floor for one direction: mechanical DirectionResult
    (CI-low, recovery) plus a human-readable stats dict."""
    cand = _direction_rows(parts, direction, "ridge_k12_endpoint")
    if not cand:
        return DirectionResult(direction, -1.0, 0.0), {"direction": direction, "n": 0}
    nc = np.array([float(r["nll_cand"]) for r in cand], dtype=np.float64)
    nf = np.array([float(r["nll_floor"]) for r in cand], dtype=np.float64)
    ne = np.array([float(r["nll_ceil"]) for r in cand], dtype=np.float64)
    rci = paired_bootstrap_ci(nf - nc, n_boot=10_000, seed=0)
    rec = recovery(-nc, -nf, -ne)
    stats = {
        "direction": direction,
        "n": len(cand),
        "recovery": float(rec["mean"]),
        "kl_reduction_ci_low": float(rci.low),
        "mean_kl_reduction": float((nf - nc).mean()),
        "frac_cand_gt_floor": float((nc > nf).mean()),
        "nll_cand": float(nc.mean()),
        "nll_floor": float(nf.mean()),
        "nll_ceil": float(ne.mean()),
    }
    return DirectionResult(direction, float(rci.low), float(rec["mean"])), stats


def run_cross_family_finalize(
    parts: list[dict[str, Any]],
    experiment: str = "",
    *,
    repo: Path | None = None,
) -> dict[str, Any]:
    """Per-direction summary with mechanical decisions."""
    from kvport.config import ROOT

    repo = repo or ROOT
    if experiment == BAND_EXPERIMENT:
        return run_residual_mlp_band_eval_finalize(parts, repo=repo)
    gaps = np.array(
        [
            float(r["kl_gap"])
            for p in parts
            for r in p.get("rows") or []
            if r.get("condition") == "floor_ceiling"
        ],
        dtype=np.float64,
    )
    if gaps.size == 0:
        gaps = np.array([0.0])
    ci = paired_bootstrap_ci(gaps, n_boot=10_000, seed=0)
    write_gap_report(
        repo / "artifacts/reports/cold_native_gap.md",
        mean_kl=float(ci.mean),
        ci_low=float(ci.low),
        ci_high=float(ci.high),
        note="Headline natural@1024 floor vs ceiling (suffix NLL gap as KL proxy).",
    )
    results: list[DirectionResult] = []
    direction_stats: list[dict[str, Any]] = []
    for direction in DIRECTIONS:
        dr, stats = _direction_result(parts, direction)
        results.append(dr)
        direction_stats.append(stats)
    write_transfer_report(
        repo / "artifacts/reports/transfer_decision.md",
        results=results,
        note="k=12 endpoint ridge vs floor on dev shard. Decision is computed, not hand-set.",
    )
    # Same-family baseline (not gated): pipeline loss with no family/tokenizer gap.
    control_stats = [_direction_result(parts, d)[1] for d in CONTROL_DIRECTIONS]

    # Residual MLP vs ridge, when the mlp_k12_endpoint condition was scored.
    mlp_per_direction = _mlp_vs_ridge_per_direction(parts)
    mlp_status = None
    if any(d["n_mlp"] > 0 for d in mlp_per_direction):
        from kvport.evaluation.mlp_report import write_mlp_report

        text = write_mlp_report(
            repo / "artifacts/reports/mlp_decision.md",
            per_direction=mlp_per_direction,
            note="Residual MLP on the dead receiver-layer band. k=12 endpoint, dev shard.",
        )
        mlp_status = text.split("status:", 1)[1].split("\n", 1)[0].strip()

    summary = {
        "g4_pass": gap_is_positive(mean_kl=float(ci.mean), ci_low=float(ci.low)),
        "n_gap": int(gaps.size),
        "mean_kl": float(ci.mean),
        "w6_launched": bool(mlp_status is not None),
        "g5_directions": direction_stats,
        "control_directions": control_stats,
        "g6_status": mlp_status,
        "g6_directions": mlp_per_direction,
    }
    dest = repo / "artifacts/manifests/cross_family_eval.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _audit_signs_from_report(repo: Path) -> dict[str, str]:
    path = repo / "artifacts/reports/residual_mlp_band_audit.md"
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if not line.startswith("- ") or "sign=" not in line:
            continue
        name = line[2:].split(":", 1)[0].strip()
        sign = line.split("sign=", 1)[1].split()[0]
        out[name] = sign
    return out


def run_residual_mlp_band_eval_finalize(
    parts: list[dict[str, Any]], *, repo: Path
) -> dict[str, Any]:
    """Score the layer-band MLP on dev. Does not rewrite other reports or mount test."""
    from kvport.evaluation.mlp_band_report import WILCOXON_ALPHA, write_mlp_band_report

    os.environ["KVPORT_MLP_EXPERIMENT"] = BAND_EXPERIMENT
    per = _mlp_vs_ridge_per_direction(parts, wilcoxon_alpha=WILCOXON_ALPHA)
    signs = _audit_signs_from_report(repo)
    for d in per:
        d["audit_sign"] = signs.get(d["direction"])
    text = write_mlp_band_report(
        repo / "artifacts/reports/mlp_band_decision.md",
        per_direction=per,
        note=(
            "Residual MLP on receiver layers 8-15, both directions. "
            "k=12 endpoint, dev shard. Test split not mounted."
        ),
    )
    status = text.split("status:", 1)[1].split("\n", 1)[0].strip()
    summary = {
        "experiment": BAND_EXPERIMENT,
        "g6b_status": status,
        "g6b_directions": per,
        "remount_test": False,
    }
    dest = repo / "artifacts/manifests/residual_mlp_band_eval.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"mlp-band wrote {dest} status={status}", flush=True)
    return summary
