"""Qwen3-8B -> 32B within-family reproduction.

Every entry point refuses unless artifacts/reports/injection_oracle.md says PASS.
Shared tokenizer pair, endpoint transport = identity; features and targets are
RoPE-stripped K plus V, feature order (layer, head, dim); FP64 joint Grams with
column selection so k in {1, 12, all} and top-12 selection come from one pass.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor

from kvport.cloud.ridge_checks import injection_oracle_passed
from kvport.mappers.bundle import MapperBundle, load_bundle, save_bundle
from kvport.mappers.layer_select import save_r2_heatmap, selection_hash, top_k_layers
from kvport.mappers.ridge import COND_SVD, RidgeStats, mapper_param_count, r2_from_gram
from kvport.reproduce import load_reproduce_config, sign_reproduce_manifest

SRC = "qwen3_8b"
TGT = "qwen3_32b"
HEAD_DIM = 128
KV_HEADS = 8
LAYER_DIM = KV_HEADS * HEAD_DIM  # 1024 features per layer per role


def features_root() -> Path:
    return Path(os.environ.get("KVPORT_FEATURES", "/vol/features")) / "reproduce"


_COMMIT_EVERY_DOCS = 10
EVAL_SHARDS = 3  # max_containers=3; 2 GPUs each → 6 ≤ cap 10


def require_cuda(*, min_gpus: int = 1) -> None:
    """Fail closed: GPU stages never silently fall back to CPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this GPU stage; refusing CPU fallback")
    n = int(torch.cuda.device_count())
    if n < min_gpus:
        raise RuntimeError(f"need {min_gpus} GPUs, have {n}")


def gpu_probe() -> dict[str, Any]:
    """Tiny GEMM so we know the A100 is actually ticking, not just attached."""
    require_cuda(min_gpus=1)
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    y = x @ x
    torch.cuda.synchronize()
    names = [torch.cuda.get_device_name(i) for i in range(int(torch.cuda.device_count()))]
    return {
        "cuda": True,
        "gpu_count": int(torch.cuda.device_count()),
        "gpu_names": names,
        "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
        "gemm_ok": bool(torch.isfinite(y).all().item()),
    }


def _reload_features_volume() -> None:
    try:
        import modal
    except ImportError:
        return
    try:
        modal.Volume.from_name("kvport-features").reload()
    except Exception as exc:  # noqa: BLE001
        print(f"features volume reload skipped: {exc}", flush=True)


def _commit_features_volume() -> None:
    """Flush /vol/features so a timeout can resume via skipped_existing."""
    try:
        import modal
    except ImportError:
        return
    try:
        modal.Volume.from_name("kvport-features").commit()
    except Exception as exc:  # noqa: BLE001 — persist is best-effort mid-loop
        print(f"features volume commit skipped: {exc}", flush=True)


def _doc_path(model_key: str, i: int) -> Path:
    return features_root() / model_key / f"doc_{i:04d}"


def _texts_path() -> Path:
    return features_root() / "calibration_texts.jsonl"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# --------------------------------------------------------------------------- capture


def _eligible_fineweb_texts(tokenizer_check: Any, n_docs: int, seq_len: int) -> list[str]:
    from datasets import load_dataset

    from kvport.config import CONFIGS, load_yaml

    data = load_yaml(CONFIGS / "data" / "fineweb_edu.yaml")
    ds = load_dataset(
        data["repo_id"],
        name=data["subset"],
        split="train",
        revision=str(data["revision"]),
        streaming=True,
    )
    texts: list[str] = []
    for row in ds:
        text = str(row.get("text") or "")
        if not text:
            continue
        if tokenizer_check(text) < seq_len + 1:
            continue
        texts.append(text)
        if len(texts) >= n_docs:
            break
    if len(texts) < n_docs:
        raise RuntimeError(f"only {len(texts)} eligible FineWeb-Edu docs")
    return texts


def _calibration_texts(adapter: Any, n_docs: int, seq_len: int) -> list[str]:
    """The first capture run freezes the texts on the volume; later runs reuse them."""
    path = _texts_path()
    if path.exists():
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        texts = [r["text"] for r in rows[:n_docs]]
        for r, t in zip(rows, texts, strict=False):
            if _sha(t) != r["sha256"]:
                raise RuntimeError("calibration text drift on volume")
        if len(texts) == n_docs:
            return texts

    def n_tokens(text: str) -> int:
        return int(adapter.tokenize(text).token_ids.shape[-1])

    texts = _eligible_fineweb_texts(n_tokens, n_docs, seq_len)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps({"sha256": _sha(t), "text": t}) for t in texts) + "\n")
    _commit_features_volume()
    return texts


def _crop_grid(grid: Any, seq_len: int) -> Any:
    from dataclasses import replace

    return replace(
        grid,
        token_ids=grid.token_ids[:, :seq_len],
        byte_spans=grid.byte_spans[:, :seq_len],
        special_mask=grid.special_mask[:, :seq_len],
        position_ids=grid.position_ids[:, :seq_len],
    )


def _strip_cache_k(cache: Any, adapter: Any) -> Tensor:
    """Return joint KV with K RoPE-stripped (content K), fp32 math, bf16 storage."""
    from kvport.rope.base import strip_rope

    kv = cache.kv  # [L, 2, B, H, T, D], rotated K
    pos = cache.grid.position_ids[0].to(next(adapter.loaded.model.parameters()).device)
    cos, sin = adapter.rotary_cos_sin(pos)
    cos = cos.reshape(-1, cos.shape[-1])
    sin = sin.reshape(-1, sin.shape[-1])
    k = strip_rope(kv[:, 0].to(cos.device), pos, cos, sin, role="K")
    out = kv.clone()
    out[:, 0] = k.to(kv.dtype).to(kv.device)
    return out


def capture_calibration(model_key: str, *, device: str = "cuda") -> dict[str, Any]:
    """Stripped-K + V captures for 500 x 1024 docs."""
    from dataclasses import replace

    from kvport.cache_contract.io import write_cache
    from kvport.config import load_model_config
    from kvport.model_io.base import load_hf

    cfg_r = load_reproduce_config()
    n_docs, seq_len = cfg_r.train_docs, cfg_r.target_seq_len
    mcfg = load_model_config(model_key)
    n_gpu = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    device_map = "auto" if model_key == TGT and n_gpu >= 2 else None
    adapter = load_hf(mcfg, device=device, torch_dtype=torch.bfloat16, device_map=device_map)
    texts = _calibration_texts(adapter, n_docs, seq_len)
    written = 0
    skipped = 0
    hashes: dict[str, str] = {}
    t0 = time.perf_counter()
    for i, text in enumerate(texts):
        dest = _doc_path(model_key, i)
        if dest.with_suffix(".json").exists() and dest.with_suffix(".safetensors").exists():
            skipped += 1
            continue
        grid = _crop_grid(adapter.tokenize(text), seq_len)
        with torch.no_grad():
            cache = adapter.capture(grid)
            stripped = _strip_cache_k(cache, adapter)
        content = replace(cache, kv=stripped.cpu(), rope_applied=False)
        hashes[f"doc_{i:04d}"] = write_cache(dest, content)
        written += 1
        del cache, stripped, content
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if written % _COMMIT_EVERY_DOCS == 0:
            _commit_features_volume()
            print(
                f"capture {model_key} written={written} skipped={skipped} i={i}",
                flush=True,
            )
    manifest = {
        "model": model_key,
        "repo_id": mcfg.repo_id,
        "revision": mcfg.revision,
        "n_docs": n_docs,
        "seq_len": seq_len,
        "written": written,
        "skipped_existing": skipped,
        "elapsed_s": time.perf_counter() - t0,
        "texts_sha256": _sha(_texts_path().read_text()),
    }
    (features_root() / f"capture_{model_key}.json").write_text(
        json.dumps({**manifest, "doc_hashes": hashes}, indent=2, sort_keys=True) + "\n"
    )
    _commit_features_volume()
    del adapter
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return manifest


def h0_identity_32b(*, n_prompts: int = 100, device: str = "cuda") -> dict[str, Any]:
    """Self-cache identity on the 32B target, with the native floor recorded."""
    from kvport.cloud.injection_oracle import (
        _empty_cuda,
        _exc,
        _prefix_prefill_identity,
        oracle_prompts,
    )
    from kvport.config import ROOT, load_model_config
    from kvport.evaluation.self_cache import oracle_passes, run_self_cache_oracle
    from kvport.model_io.base import load_hf

    numerics = yaml.safe_load((ROOT / "specs/numerics.yaml").read_text())
    mcfg = load_model_config(TGT)
    texts = oracle_prompts(n_prompts)
    out: dict[str, Any] = {"n_prompts": n_prompts}

    adapter = load_hf(mcfg, device=device, torch_dtype=torch.bfloat16)
    bf16 = run_self_cache_oracle(adapter, texts, logits_dtype=torch.bfloat16)
    out["bf16"] = {
        "mean_kl": bf16.mean_kl,
        "top1": bf16.top1_acc,
        "greedy": bf16.greedy_acc,
        "max_abs_dlogit": bf16.max_abs_dlogit,
        "pass": oracle_passes(bf16, numerics, kind="bf16"),
        "limit_mean_kl": numerics["bf16"]["mean_kl_self_cache"],
    }
    out["native_floor"] = _prefix_prefill_identity(adapter, texts[0])
    del adapter
    _empty_cuda()

    try:
        adapter_fp = load_hf(mcfg, torch_dtype=torch.float32, device_map="auto")
        fp32 = run_self_cache_oracle(adapter_fp, texts, logits_dtype=torch.float32)
        out["fp32"] = {
            "mean_kl": fp32.mean_kl,
            "max_abs_dlogit": fp32.max_abs_dlogit,
            "pass": oracle_passes(fp32, numerics, kind="fp32"),
        }
        del adapter_fp
    except Exception as exc:  # noqa: BLE001 — record, never invent a pass
        out["fp32"] = {"error": _exc(exc)}
    _empty_cuda()
    out["h0_32b_pass"] = bool(out["bf16"]["pass"] and out.get("fp32", {}).get("pass", False))
    return out


# --------------------------------------------------------------------------- fit


class JointGram:
    """FP64 XtX/XtY/sums/YtY accumulated on device; convertible to RidgeStats."""

    def __init__(self, d_in: int, d_out: int, device: torch.device) -> None:
        self.xtx = torch.zeros(d_in, d_in, dtype=torch.float64, device=device)
        self.xty = torch.zeros(d_in, d_out, dtype=torch.float64, device=device)
        self.x_sum = torch.zeros(d_in, dtype=torch.float64, device=device)
        self.y_sum = torch.zeros(d_out, dtype=torch.float64, device=device)
        self.yty = torch.zeros(d_out, dtype=torch.float64, device=device)
        self.n = 0

    def add(self, x: Tensor, y: Tensor) -> None:
        x64 = x.to(self.xtx.device, dtype=torch.float64)
        y64 = y.to(self.xtx.device, dtype=torch.float64)
        self.xtx.addmm_(x64.T, x64)
        self.xty.addmm_(x64.T, y64)
        self.x_sum += x64.sum(dim=0)
        self.y_sum += y64.sum(dim=0)
        self.yty += (y64**2).sum(dim=0)
        self.n += int(x64.shape[0])

    def stats_cpu(self) -> tuple[RidgeStats, np.ndarray]:
        stats = RidgeStats(
            xtx=self.xtx.cpu().numpy(),
            xty=self.xty.cpu().numpy(),
            x_sum=self.x_sum.cpu().numpy(),
            y_sum=self.y_sum.cpu().numpy(),
            n=self.n,
        )
        return stats, self.yty.cpu().numpy()


def rows_from_joint(kv: Tensor, role: int, stride: int) -> Tensor:
    """[L, 2, 1, H, T, D] -> strided rows [T', L*H*D] in (layer, head, dim) order."""
    z = kv[:, role, 0]  # [L, H, T, D]
    z = z[:, :, ::stride, :]
    return z.permute(2, 0, 1, 3).reshape(z.shape[2], -1)


def solve_gram_gpu(
    xtx: Tensor,
    xty: Tensor,
    x_sum: Tensor,
    y_sum: Tensor,
    n: int,
    lam: float,
    *,
    cond_threshold: float = COND_SVD,
) -> tuple[Tensor, Tensor, bool]:
    """Centered ridge from fp64 Grams on GPU: Cholesky, SVD fallback."""
    mx = x_sum / n
    my = y_sum / n
    xtx_c = xtx - n * torch.outer(mx, mx)
    xty_c = xty - n * torch.outer(mx, my)
    a = xtx_c + lam * torch.eye(xtx.shape[0], dtype=torch.float64, device=xtx.device)
    used_svd = False
    try:
        cho = torch.linalg.cholesky(a)
        w = torch.cholesky_solve(xty_c, cho)
    except Exception:  # noqa: BLE001 — ill-conditioned: SVD fallback
        used_svd = True
        u, s, vt = torch.linalg.svd(a, full_matrices=False)
        s_inv = torch.where(s > 1e-12, 1.0 / s, torch.zeros_like(s))
        w = (vt.T * s_inv) @ (u.T @ xty_c)
    b = my - w.T @ mx
    if not (torch.isfinite(w).all() and torch.isfinite(b).all()):
        raise RuntimeError("non-finite gram ridge solution")
    del a
    return w, b, used_svd


def _layer_cols(layers: list[int]) -> np.ndarray:
    return np.concatenate([np.arange(s * LAYER_DIM, (s + 1) * LAYER_DIM) for s in layers])


def accumulate_role_grams(
    role: int,
    *,
    n_src_layers: int,
    n_tgt_layers: int,
    n_docs: int,
    val_docs: int,
    stride: int,
    device: torch.device,
) -> tuple[JointGram, JointGram]:
    from kvport.cache_contract.io import read_cache

    d_in = n_src_layers * LAYER_DIM
    d_out = n_tgt_layers * LAYER_DIM
    train = JointGram(d_in, d_out, device)
    val = JointGram(d_in, d_out, device)
    cut = n_docs - val_docs
    for i in range(n_docs):
        src = read_cache(_doc_path(SRC, i))
        tgt = read_cache(_doc_path(TGT, i))
        if not torch.equal(src.grid.token_ids, tgt.grid.token_ids):
            raise RuntimeError(f"doc {i}: 8B/32B token grids differ — tokenizers not identical")
        x = rows_from_joint(src.kv, role, stride).to(device, dtype=torch.float32)
        y = rows_from_joint(tgt.kv, role, stride).to(device, dtype=torch.float32)
        (train if i < cut else val).add(x, y)
        del src, tgt, x, y
        if (i + 1) % 25 == 0:
            mem = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            print(f"accumulate role={role} doc {i + 1}/{n_docs} allocated_gb={mem:.1f}", flush=True)
    return train, val


def _selection_r2(
    train: RidgeStats,
    val: RidgeStats,
    val_yty: np.ndarray,
    *,
    n_src: int,
    n_tgt: int,
    lam: float,
    device: torch.device,
) -> np.ndarray:
    """Single-source held-out R² [n_src, n_tgt] from joint Grams."""
    r2 = np.zeros((n_src, n_tgt))
    for s in range(n_src):
        cols = _layer_cols([s])
        w, b, _ = solve_gram_gpu(
            torch.as_tensor(train.xtx[np.ix_(cols, cols)], device=device),
            torch.as_tensor(train.xty[cols], device=device),
            torch.as_tensor(train.x_sum[cols], device=device),
            torch.as_tensor(train.y_sum, device=device),
            train.n,
            lam,
        )
        w_np, b_np = w.cpu().numpy(), b.cpu().numpy()
        v_s = val.select_columns(cols)
        for t in range(n_tgt):
            ocols = np.arange(t * LAYER_DIM, (t + 1) * LAYER_DIM)
            r2[s, t] = float(
                np.nanmean(
                    r2_from_gram(
                        v_s.select_outputs(ocols),
                        val_yty[ocols],
                        w_np[:, ocols],
                        b_np[ocols],
                    )
                )
            )
        del w, b
    return r2


def _gpu_gram_slices(
    xtx: Tensor,
    xty: Tensor,
    x_sum: Tensor,
    y_sum: Tensor,
    cols: np.ndarray,
    ocols: np.ndarray,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Index joint Grams on-device. Avoids np.ix_ host copies of the 36k×36k block."""
    cols_t = torch.as_tensor(np.asarray(cols), device=xtx.device, dtype=torch.long)
    ocols_t = torch.as_tensor(np.asarray(ocols), device=xtx.device, dtype=torch.long)
    if cols_t.numel() == xtx.shape[0]:
        xtx_s = xtx
        xty_s = xty.index_select(1, ocols_t)
        x_sum_s = x_sum
    else:
        xtx_s = xtx.index_select(0, cols_t).index_select(1, cols_t)
        xty_s = xty.index_select(0, cols_t).index_select(1, ocols_t)
        x_sum_s = x_sum.index_select(0, cols_t)
    y_sum_s = y_sum.index_select(0, ocols_t)
    return xtx_s, xty_s, x_sum_s, y_sum_s


def fit_reproduction(*, device: str = "cuda") -> dict[str, Any]:
    """Shared K/V selection R², top-12, ridge bundles at k in {1, 12, all}."""
    from kvport.config import load_model_config

    require_cuda(min_gpus=1)
    probe = gpu_probe()
    print(f"fit GPU probe: {probe}", flush=True)
    cfg_r = load_reproduce_config()
    src_cfg = load_model_config(SRC)
    tgt_cfg = load_model_config(TGT)
    n_src, n_tgt = src_cfg.expected_layers, tgt_cfg.expected_layers
    dev = torch.device("cuda")
    lam = cfg_r.ridge_lambda
    ks: list[int | str] = [k if k == "all" else int(k) for k in cfg_r.k_sweep]
    out: dict[str, Any] = {"lambda": lam, "k_sweep": [str(k) for k in ks], "gpu_probe": probe}

    # Phase 1 — accumulate both roles' Grams (GPU), park them on CPU.
    grams: dict[str, tuple[RidgeStats, RidgeStats, np.ndarray]] = {}
    t0 = time.perf_counter()
    for role, role_name in ((0, "K"), (1, "V")):
        print(f"fit accumulate {role_name} on {dev}", flush=True)
        train_g, val_g = accumulate_role_grams(
            role,
            n_src_layers=n_src,
            n_tgt_layers=n_tgt,
            n_docs=cfg_r.train_docs,
            val_docs=100,
            stride=cfg_r.calibration_stride,
            device=dev,
        )
        train_stats, _ = train_g.stats_cpu()
        val_stats, val_yty = val_g.stats_cpu()
        grams[role_name] = (train_stats, val_stats, val_yty)
        del train_g, val_g
        torch.cuda.empty_cache()
        print(
            f"fit accumulate {role_name} done "
            f"allocated_gb={torch.cuda.memory_allocated() / 1e9:.1f}",
            flush=True,
        )
    out["accumulate_s"] = time.perf_counter() - t0

    # Phase 2 — selection shared across roles: rank by mean of K/V held-out R².
    t0 = time.perf_counter()
    r2_by_role: dict[str, np.ndarray] = {}
    for role_name in ("K", "V"):
        train_stats, val_stats, val_yty = grams[role_name]
        r2_by_role[role_name] = _selection_r2(
            train_stats, val_stats, val_yty, n_src=n_src, n_tgt=n_tgt, lam=lam, device=dev
        )
        save_r2_heatmap(features_root() / f"r2_reproduction_{role_name}.csv", r2_by_role[role_name])
        out[f"r2_{role_name}"] = r2_by_role[role_name].tolist()
    _commit_features_volume()
    r2_mean = 0.5 * (r2_by_role["K"] + r2_by_role["V"])
    topk = top_k_layers(r2_mean, min(cfg_r.k, n_src))
    out[f"top{cfg_r.k}_hash"] = selection_hash(topk)
    out["selection_s"] = time.perf_counter() - t0
    print(f"fit selection done in {out['selection_s']:.1f}s", flush=True)

    # Phase 3 — fits per (k, role, target layer); one shared column set per layer.
    bundles: dict[str, MapperBundle] = {}
    sel_by_k: dict[str, list[list[int]]] = {}
    for k in ks:
        key = str(k)
        if k == "all":
            sel_by_k[key] = [list(range(n_src))] * n_tgt
        elif int(k) == cfg_r.k:
            sel_by_k[key] = topk
        else:
            sel_by_k[key] = [row[: int(k)] for row in topk]
        bundles[key] = MapperBundle(
            k=(n_src if k == "all" else int(k)),
            l_t=n_tgt,
            h_t=KV_HEADS,
            d_in=(n_src if k == "all" else int(k)) * LAYER_DIM,
            d_out=HEAD_DIM,
            lambda_=lam,
            transport="endpoint",
            topk=sel_by_k[key],
            model_revisions={SRC: src_cfg.revision, TGT: tgt_cfg.revision},
        )
    t0 = time.perf_counter()
    for role_name in ("K", "V"):
        train_stats, val_stats, val_yty = grams[role_name]
        print(f"fit upload {role_name} grams to GPU", flush=True)
        xtx_t = torch.as_tensor(train_stats.xtx, device=dev)
        xty_t = torch.as_tensor(train_stats.xty, device=dev)
        x_sum_t = torch.as_tensor(train_stats.x_sum, device=dev)
        y_sum_t = torch.as_tensor(train_stats.y_sum, device=dev)
        print(
            f"fit {role_name} grams on GPU allocated_gb={torch.cuda.memory_allocated() / 1e9:.1f}",
            flush=True,
        )
        for k in ks:
            key = str(k)
            bundle = bundles[key]
            val_r2_layers: list[float] = []
            for t in range(n_tgt):
                cols = _layer_cols(sel_by_k[key][t])
                ocols = np.arange(t * LAYER_DIM, (t + 1) * LAYER_DIM)
                xtx_s, xty_s, x_sum_s, y_sum_s = _gpu_gram_slices(
                    xtx_t, xty_t, x_sum_t, y_sum_t, cols, ocols
                )
                w, b, _ = solve_gram_gpu(xtx_s, xty_s, x_sum_s, y_sum_s, train_stats.n, lam)
                w32 = w.float().cpu().numpy()
                b32 = b.float().cpu().numpy()
                for h in range(KV_HEADS):
                    sl = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
                    bundle.add(t, h, role_name, w32[:, sl], b32[sl])
                v_sel = val_stats.select_columns(cols).select_outputs(ocols)
                val_r2_layers.append(
                    float(np.nanmean(r2_from_gram(v_sel, val_yty[ocols], w32, b32)))
                )
                del w, b, xtx_s, xty_s, x_sum_s, y_sum_s
                if (t + 1) % 8 == 0 or t + 1 == n_tgt:
                    print(
                        f"fit fit {role_name} k={key} layer {t + 1}/{n_tgt} "
                        f"allocated_gb={torch.cuda.memory_allocated() / 1e9:.1f}",
                        flush=True,
                    )
            out[f"val_r2_{role_name}_k{key}"] = float(np.mean(val_r2_layers))
        del xtx_t, xty_t, x_sum_t, y_sum_t
        torch.cuda.empty_cache()
    out["fit_s"] = time.perf_counter() - t0
    print(f"fit phase-3 solves done in {out['fit_s']:.1f}s", flush=True)

    n_params_expected = mapper_param_count(n_tgt, KV_HEADS, cfg_r.k, KV_HEADS, HEAD_DIM, HEAD_DIM)
    out["bundles"] = {}
    for k in ks:
        key = str(k)
        sha = save_bundle(bundles[key], features_root() / f"bundle_k{key}")
        out["bundles"][key] = {"sha256": sha, "n_params": bundles[key].n_params()}
        _commit_features_volume()
        print(f"fit saved bundle_k{key} n_params={out['bundles'][key]['n_params']}", flush=True)
    out["n_params_k12"] = bundles[str(cfg_r.k)].n_params()
    out["n_params_expected"] = n_params_expected
    out["param_count_ok"] = bool(bundles[str(cfg_r.k)].n_params() == n_params_expected)
    out["device"] = str(dev)
    return out


# --------------------------------------------------------------------------- eval


def _wikitext_chunk_ids(adapter: Any) -> list[Tensor]:
    from datasets import load_dataset

    from kvport.config import CONFIGS, load_yaml
    from kvport.metrics.ppl import iter_nonoverlapping_chunks

    cfg = load_yaml(CONFIGS / "data" / "wikitext2.yaml")
    ds = load_dataset(cfg["repo_id"], cfg["subset"], split="test", revision=str(cfg["revision"]))
    text = "\n\n".join(str(r["text"]) for r in ds)
    ids = adapter.tokenize(text).token_ids.reshape(-1)
    chunks = iter_nonoverlapping_chunks(ids, int(cfg["chunk_tokens"]))
    return chunks[: int(cfg["chunks"])]


def _suffix_nll_full_forward(model: Any, ids: Tensor, prefix: int) -> Tensor:
    from kvport.metrics.ppl import prefix_suffix_nll

    with torch.no_grad():
        out = model(ids.unsqueeze(0), use_cache=False)
    nll = prefix_suffix_nll(out.logits[0].float(), ids, prefix_len=prefix)
    del out
    return nll.cpu()


def _cache_forward_kwargs(past: int, total_len: int, device: torch.device) -> dict[str, Tensor]:
    """Multi-token continuation: mask must cover prefix cache + new tokens.

    One-token bootstrap omits attention_mask (different causal kernel). A
    1024-token suffix without a full-length mask lets HF build a q_len×q_len
    mask and ignore past_key_values.
    """
    return {
        "position_ids": torch.arange(past, total_len, device=device).unsqueeze(0),
        "cache_position": torch.arange(past, total_len, device=device),
        "attention_mask": torch.ones(1, total_len, device=device, dtype=torch.long),
    }


def _ending_score_index(ctx_len: int, past: int) -> int:
    """Logit row in the cache-forward step that predicts the first ending token."""
    start = int(ctx_len) - 1 - int(past)
    if start < 0:
        raise ValueError(f"cache past={past} longer than ctx_len-1={ctx_len - 1}")
    return start


def _suffix_nll_with_cache(model: Any, cache: Any, ids: Tensor, prefix: int) -> Tensor:
    """Cache holds tokens [0..prefix-2]; forward [prefix-1..T-1]; score ids[prefix:]."""
    from kvport.cache_contract.adapters import to_past_key_values_for_model
    from kvport.metrics.ppl import nll_from_logits

    device = next(model.parameters()).device
    past = int(cache.kv.shape[-2])
    total_len = int(ids.shape[-1])
    if past >= total_len or past < 0:
        raise ValueError(f"empty cache continuation past={past} total={total_len}")
    pkv = to_past_key_values_for_model(cache, model)
    step = ids[past:].unsqueeze(0).to(device)
    if step.shape[-1] == 0:
        raise ValueError(f"empty decode step past={past} total={total_len}")
    kwargs = _cache_forward_kwargs(past, total_len, device)
    with torch.no_grad():
        out = model(step, past_key_values=pkv, use_cache=True, **kwargs)
    logits = out.logits[0].float()  # predicts ids[past+1 .. T]
    labels = ids[past + 1 :].to(device)
    nll_all = nll_from_logits(logits[:-1], labels)
    del out, pkv
    return nll_all[prefix - 1 - past :].cpu()


def _load_tgt_32b() -> Any:
    """32B bf16 needs 2×A100 + device_map=auto (a single GPU runs out of memory)."""
    from kvport.config import load_model_config
    from kvport.model_io.base import load_hf

    require_cuda(min_gpus=2)
    probe = gpu_probe()
    print(f"GPU probe before 32B load: {probe}", flush=True)
    adapter = load_hf(
        load_model_config(TGT),
        device="cuda",
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    n_cuda = sum(1 for p in adapter.loaded.model.parameters() if p.device.type == "cuda")
    if n_cuda == 0:
        raise RuntimeError("32B loaded with zero CUDA parameters")
    print(
        f"32B on CUDA params={n_cuda} allocated_gb={torch.cuda.memory_allocated() / 1e9:.1f}",
        flush=True,
    )
    return adapter


def standalone_32b_shard(shard_i: int, n_shards: int = EVAL_SHARDS) -> dict[str, Any]:
    """One of N Modal GPU workers: WikiText + HellaSwag items where index % N == shard_i."""
    from kvport.evaluation.hellaswag import load_hellaswag_subset, score_item

    if not (0 <= shard_i < n_shards):
        raise ValueError(f"shard_i {shard_i} not in [0, {n_shards})")
    adapter = _load_tgt_32b()
    model = adapter.loaded.model
    dev = next(model.parameters()).device
    cfg_r = load_reproduce_config()
    prefix = 1024
    chunks = _wikitext_chunk_ids(adapter)
    ppl_chunks: list[dict[str, Any]] = []
    for idx, ids in enumerate(chunks):
        if idx % n_shards != shard_i:
            continue
        nll = _suffix_nll_full_forward(model, ids.to(dev), prefix)
        ppl_chunks.append(
            {
                "index": idx,
                "nll": [float(x) for x in nll],
                "mean_nll": float(nll.mean()),
            }
        )
        if len(ppl_chunks) % 5 == 0:
            print(
                f"standalone shard {shard_i} ppl {len(ppl_chunks)} "
                f"allocated_gb={torch.cuda.memory_allocated() / 1e9:.1f}",
                flush=True,
            )
        del nll
    items = load_hellaswag_subset(cfg_r.hellaswag_n)
    hs_rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if idx % n_shards != shard_i:
            continue
        lls: list[float] = []
        lens: list[int] = []
        ctx_len = int(adapter.tokenize(item.context).token_ids.shape[-1])
        for ending in item.endings:
            ids = adapter.tokenize(item.context + ending).token_ids.reshape(-1).to(dev)
            start = max(ctx_len - 1, 0)
            with torch.no_grad():
                out = model(ids.unsqueeze(0), use_cache=False)
            logp = torch.nn.functional.log_softmax(out.logits[0].float(), dim=-1)
            picks = logp[torch.arange(start, ids.shape[-1] - 1), ids[start + 1 :]]
            lls.append(float(picks.sum()))
            lens.append(int(ids.shape[-1] - 1 - start))
            del out
        scores, gold = score_item(lls, lens, item.gold)
        hs_rows.append(
            {
                "index": idx,
                "scores": scores,
                "gold": gold,
                "correct": int(int(np.argmax(scores)) == gold),
            }
        )
        if len(hs_rows) % 25 == 0:
            print(
                f"standalone shard {shard_i} hs {len(hs_rows)} "
                f"allocated_gb={torch.cuda.memory_allocated() / 1e9:.1f}",
                flush=True,
            )
    return {
        "shard": shard_i,
        "n_shards": n_shards,
        "gpu_probe": gpu_probe(),
        "ppl_chunks": ppl_chunks,
        "hs": hs_rows,
    }


def merge_standalone_shards(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Coordinator merge; CPU-safe. One writer commits the volume JSON."""
    from kvport.evaluation.hellaswag import acc_norm_with_gold
    from kvport.metrics.ppl import prefix_ppl

    chunks: dict[int, list[float]] = {}
    means: dict[int, float] = {}
    hs_rows: dict[int, tuple[list[float], int]] = {}
    hs_correct: dict[int, int] = {}
    probes: list[Any] = []
    for part in parts:
        probes.append(part.get("gpu_probe"))
        for row in part["ppl_chunks"]:
            chunks[int(row["index"])] = [float(x) for x in row["nll"]]
            means[int(row["index"])] = float(row["mean_nll"])
        for row in part["hs"]:
            hs_rows[int(row["index"])] = (list(row["scores"]), int(row["gold"]))
            hs_correct[int(row["index"])] = int(row["correct"])
    n_chunks = len(chunks)
    if set(chunks) != set(range(n_chunks)):
        raise RuntimeError(f"ppl shard gap: {sorted(chunks)}")
    nll_cat = torch.tensor([x for i in range(n_chunks) for x in chunks[i]], dtype=torch.float32)
    n_hs = len(hs_rows)
    if set(hs_rows) != set(range(n_hs)):
        raise RuntimeError(f"hs shard gap: {sorted(hs_rows)}")
    scored = [hs_rows[i] for i in range(n_hs)]
    return {
        "wikitext_chunks": n_chunks,
        "prefix_tokens": 1024,
        "standalone_ppl": prefix_ppl(nll_cat),
        "per_chunk_mean_nll": [means[i] for i in range(n_chunks)],
        "hellaswag": {
            "n": n_hs,
            "acc_norm": acc_norm_with_gold(scored),
            "correct": [hs_correct[i] for i in range(n_hs)],
        },
        "n_shards": len(parts),
        "gpu_probes": probes,
    }


def persist_standalone(result: dict[str, Any]) -> dict[str, Any]:
    dest = features_root() / "standalone_32b.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in result.items() if k != "gpu_probes"}
    dest.write_text(json.dumps(slim, indent=2, sort_keys=True) + "\n")
    return result


def standalone_32b(*, device: str = "cuda") -> dict[str, Any]:
    """Sequential fallback (one container). Modal uses sharded starmap."""
    del device
    return persist_standalone(merge_standalone_shards([standalone_32b_shard(0, 1)]))


def _mapped_prefix_cache(
    src_adapter: Any,
    tgt_adapter: Any,
    bundle: MapperBundle,
    weights_dev: dict[str, Tensor],
    grid_prefix: Any,
    *,
    stride: int = 1,
) -> Any:
    """Capture 8B content KV, map per (target layer, role), apply 32B RoPE-K."""
    from kvport.types import CanonicalCache

    n_tgt = bundle.l_t
    expect = int(tgt_adapter.loaded.cfg.expected_layers)
    if n_tgt <= 0:
        raise RuntimeError("bundle.l_t is 0; load_bundle dropped target depth")
    if n_tgt != expect:
        raise RuntimeError(f"bundle.l_t={n_tgt} != target layers {expect}")
    with torch.no_grad():
        cache = src_adapter.capture(grid_prefix)
        stripped = _strip_cache_k(cache, src_adapter)
    dev = weights_dev["device"]
    t_len = stripped.shape[-2]
    x_by_role = {
        role: rows_from_joint(stripped, idx, stride).to(dev, dtype=torch.float32)
        for role, idx in (("K", 0), ("V", 1))
    }
    tgt_dev = next(tgt_adapter.loaded.model.parameters()).device
    mapped = torch.empty(
        n_tgt, 2, 1, KV_HEADS, t_len, HEAD_DIM, dtype=torch.bfloat16, device=tgt_dev
    )
    for role_idx, role in ((0, "K"), (1, "V")):
        x = x_by_role[role]
        for t in range(n_tgt):
            cols = weights_dev[f"cols_{t}"]
            w = weights_dev[f"W_{t}_{role}"]
            b = weights_dev[f"b_{t}_{role}"]
            y = x[:, cols] @ w + b  # [T, 1024]
            mapped[t, role_idx, 0] = (
                y.reshape(t_len, KV_HEADS, HEAD_DIM).permute(1, 0, 2).to(torch.bfloat16).to(tgt_dev)
            )
    pos = grid_prefix.position_ids[0].to(tgt_dev)
    cos, sin = tgt_adapter.rotary_cos_sin(pos)
    from kvport.rope.base import apply_rope

    k_rot = apply_rope(
        mapped[:, 0].float(),
        pos,
        cos.reshape(-1, cos.shape[-1]),
        sin.reshape(-1, sin.shape[-1]),
        role="K",
    )
    mapped[:, 0] = k_rot.to(torch.bfloat16)
    del cache, stripped, x_by_role
    return CanonicalCache(
        kv=mapped,
        rope_applied=True,
        grid=grid_prefix,
        manifest_hash="",
        capture_point=tgt_adapter.loaded.cfg.capture_point,
        model_revision=tgt_adapter.loaded.cfg.revision,
    )


def _bundle_to_device(bundle: MapperBundle, device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {"device": device}
    for t in range(bundle.l_t):
        sel = bundle.topk[t] if bundle.topk else list(range(bundle.k))
        out[f"cols_{t}"] = torch.as_tensor(_layer_cols(sel), device=device)
        for role in ("K", "V"):
            w = np.concatenate(
                [bundle.weights[bundle.key(t, h, role)] for h in range(KV_HEADS)], axis=1
            )
            b = np.concatenate(
                [bundle.biases[bundle.key(t, h, role)] for h in range(KV_HEADS)], axis=0
            )
            out[f"W_{t}_{role}"] = torch.as_tensor(w, device=device, dtype=torch.float32)
            out[f"b_{t}_{role}"] = torch.as_tensor(b, device=device, dtype=torch.float32)
    return out


def transfer_eval_k(
    key: str,
    *,
    device_src: str = "cuda:0",
    device_tgt: str = "cuda:1",
) -> dict[str, Any]:
    """One Modal 2-GPU worker: a single k in {1, 12, all}."""
    from kvport.config import load_model_config
    from kvport.evaluation.hellaswag import load_hellaswag_subset
    from kvport.metrics.ppl import prefix_ppl
    from kvport.metrics.stats import paired_bootstrap_ci
    from kvport.model_io.base import load_hf

    require_cuda(min_gpus=2)
    _reload_features_volume()
    probe = gpu_probe()
    print(f"transfer k={key} GPU probe: {probe}", flush=True)
    cfg_r = load_reproduce_config()
    src_adapter = load_hf(load_model_config(SRC), device=device_src, torch_dtype=torch.bfloat16)
    tgt_adapter = _load_tgt_32b()
    if next(src_adapter.loaded.model.parameters()).device.type != "cuda":
        raise RuntimeError("8B source is not on CUDA")
    if next(tgt_adapter.loaded.model.parameters()).device.type != "cuda":
        raise RuntimeError("32B target is not on CUDA")
    tgt_model = tgt_adapter.loaded.model
    standalone = json.loads((features_root() / "standalone_32b.json").read_text())
    chunks = _wikitext_chunk_ids(src_adapter)
    prefix = 1024
    dev0 = torch.device(device_src)
    hs_items = load_hellaswag_subset(cfg_r.hellaswag_n)
    bundle = load_bundle(features_root() / f"bundle_k{key}")
    weights_dev = _bundle_to_device(bundle, dev0)
    nll_chunks = []
    for i, ids in enumerate(chunks):
        grid = _grid_from_ids(src_adapter, ids[: prefix - 1])
        cache = _mapped_prefix_cache(src_adapter, tgt_adapter, bundle, weights_dev, grid)
        nll = _suffix_nll_with_cache(tgt_model, cache, ids, prefix)
        nll_chunks.append(nll)
        del cache
        if (i + 1) % 10 == 0:
            print(
                f"transfer k={key} ppl {i + 1}/{len(chunks)} "
                f"allocated_gb={torch.cuda.memory_allocated() / 1e9:.1f}",
                flush=True,
            )
    nll_cat = torch.cat(nll_chunks)
    ppl_t = prefix_ppl(nll_cat)
    ratio = ppl_t / standalone["standalone_ppl"]
    per_chunk = np.array([float(x.mean()) for x in nll_chunks])
    base = np.array(standalone["per_chunk_mean_nll"])[: len(per_chunk)]
    ci = paired_bootstrap_ci(per_chunk - base, n_boot=10_000, seed=0)
    row: dict[str, Any] = {
        "transfer_ppl": ppl_t,
        "prefix_ppl_ratio": ratio,
        "nll_gap_ci_low": ci.low,
        "nll_gap_ci_high": ci.high,
        "ratio_ci_low": float(np.exp(ci.low)),
        "ratio_ci_high": float(np.exp(ci.high)),
    }
    if key in ("12", "all"):
        row["hellaswag"] = _hellaswag_transfer(
            src_adapter, tgt_adapter, bundle, weights_dev, hs_items
        )
    return {
        "key": str(key),
        "row": row,
        "standalone_ppl": standalone["standalone_ppl"],
        "gpu_probe": gpu_probe(),
    }


def merge_transfer_shards(
    parts: list[dict[str, Any]], *, ks: tuple[str, ...] = ("12", "1", "all")
) -> dict[str, Any]:
    by_key = {str(p["key"]): p for p in parts}
    missing = [k for k in ks if k not in by_key]
    if missing:
        raise RuntimeError(f"transfer shard missing k={missing}")
    standalone_ppl = float(parts[0]["standalone_ppl"])
    results: dict[str, Any] = {
        "ks": list(ks),
        "standalone_ppl": standalone_ppl,
        "gpu_probes": [p.get("gpu_probe") for p in parts],
    }
    for key in ks:
        results[f"k{key}"] = by_key[key]["row"]
    k1 = results.get("k1")
    kall = results.get("kall")
    if isinstance(k1, dict) and isinstance(kall, dict):
        if float(k1["transfer_ppl"]) == float(kall["transfer_ppl"]) and float(
            k1["prefix_ppl_ratio"]
        ) == float(kall["prefix_ppl_ratio"]):
            raise RuntimeError(
                "k=1 and k=all PPL are bit-identical; mapped cache is not in the score"
            )
    return results


def persist_transfer(results: dict[str, Any]) -> dict[str, Any]:
    dest = features_root() / "transfer_8b_32b.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in results.items() if k != "gpu_probes"}
    dest.write_text(json.dumps(slim, indent=2, sort_keys=True, default=str) + "\n")
    return results


def transfer_eval(
    *,
    ks: tuple[str, ...] = ("12", "1", "all"),
    device_src: str = "cuda:0",
    device_tgt: str = "cuda:1",
) -> dict[str, Any]:
    """Sequential fallback. Modal starmaps one k per 2-GPU container."""
    parts = [transfer_eval_k(key, device_src=device_src, device_tgt=device_tgt) for key in ks]
    return persist_transfer(merge_transfer_shards(parts, ks=ks))


def _grid_from_ids(adapter: Any, ids: Tensor) -> Any:
    from kvport.types import TokenGrid

    t = int(ids.shape[-1])
    return TokenGrid(
        token_ids=ids.reshape(1, t).cpu(),
        byte_spans=torch.full((1, t, 2), -1, dtype=torch.int64),
        special_mask=torch.zeros(1, t, dtype=torch.bool),
        position_ids=torch.arange(t, dtype=torch.int64).reshape(1, t),
        tokenizer_revision=adapter.loaded.cfg.tokenizer_revision,
    )


def _hellaswag_transfer(
    src_adapter: Any,
    tgt_adapter: Any,
    bundle: MapperBundle,
    weights_dev: dict[str, Any],
    items: list[Any],
) -> dict[str, Any]:
    from kvport.cache_contract.adapters import to_past_key_values_for_model
    from kvport.evaluation.hellaswag import acc_norm_with_gold, score_item

    tgt_model = tgt_adapter.loaded.model
    dev_t = next(tgt_model.parameters()).device
    scored = []
    correctness = []
    for item in items:
        ctx_ids = src_adapter.tokenize(item.context).token_ids.reshape(-1)
        if ctx_ids.shape[-1] < 2:
            continue
        grid = _grid_from_ids(src_adapter, ctx_ids[:-1])
        cache = _mapped_prefix_cache(src_adapter, tgt_adapter, bundle, weights_dev, grid)
        past = int(cache.kv.shape[-2])
        lls: list[float] = []
        lens: list[int] = []
        for ending in item.endings:
            full = src_adapter.tokenize(item.context + ending).token_ids.reshape(-1)
            step_ids = full[past:].to(dev_t)
            pkv = to_past_key_values_for_model(cache, tgt_model)
            kwargs = _cache_forward_kwargs(past, int(full.shape[-1]), dev_t)
            with torch.no_grad():
                out = tgt_model(
                    step_ids.unsqueeze(0), past_key_values=pkv, use_cache=True, **kwargs
                )
            logp = torch.nn.functional.log_softmax(out.logits[0].float(), dim=-1)
            # logits[j] predicts full[past+1+j]; ending starts at ctx_len.
            ctx_len = int(ctx_ids.shape[-1])
            start_in_step = _ending_score_index(ctx_len, past)
            labels = full[past + 1 :].to(dev_t)
            picks = logp[torch.arange(start_in_step, logp.shape[0] - 1), labels[start_in_step:]]
            lls.append(float(picks.sum()))
            lens.append(int(full.shape[-1] - ctx_len))
            del out, pkv
        row = score_item(lls, [max(x, 1) for x in lens], item.gold)
        scored.append(row)
        correctness.append(int(int(np.argmax(row[0])) == row[1]))
        del cache
        if len(scored) % 25 == 0:
            print(
                f"transfer HS {len(scored)}/{len(items)} "
                f"allocated_gb={torch.cuda.memory_allocated() / 1e9:.1f}",
                flush=True,
            )
    return {"n": len(scored), "acc_norm": acc_norm_with_gold(scored), "correct": correctness}


def diagnose_transfer_scoring(*, n_chunks: int = 4) -> dict[str, Any]:
    """Same chunks: native full-forward vs native self-cache vs mapped k=12/k=1.

    Uses the sharded 32B load (device_map=auto).
    """
    from kvport.config import load_model_config
    from kvport.metrics.ppl import prefix_ppl
    from kvport.model_io.base import load_hf

    require_cuda(min_gpus=2)
    _reload_features_volume()
    prefix = 1024
    probe0 = gpu_probe()
    print(f"transfer probe start {probe0}", flush=True)
    tgt_adapter = _load_tgt_32b()
    tgt_model = tgt_adapter.loaded.model
    chunks = _wikitext_chunk_ids(tgt_adapter)[:n_chunks]
    if len(chunks) < n_chunks:
        raise RuntimeError(f"need {n_chunks} WikiText chunks, got {len(chunks)}")
    nll_full: list[Tensor] = []
    nll_cache: list[Tensor] = []
    per_full: list[float] = []
    per_cache: list[float] = []
    for i, ids in enumerate(chunks):
        ids_cpu = ids.reshape(-1)
        nll_f = _suffix_nll_full_forward(tgt_model, ids_cpu, prefix)
        grid = _grid_from_ids(tgt_adapter, ids_cpu[: prefix - 1])
        native_cache = tgt_adapter.capture(grid)
        nll_c = _suffix_nll_with_cache(tgt_model, native_cache, ids_cpu, prefix)
        if int(nll_f.numel()) != int(nll_c.numel()):
            raise RuntimeError(
                f"chunk {i} native-cache NLL length {int(nll_c.numel())} "
                f"!= full-forward {int(nll_f.numel())}"
            )
        nll_full.append(nll_f)
        nll_cache.append(nll_c)
        per_full.append(float(nll_f.mean()))
        per_cache.append(float(nll_c.mean()))
        del native_cache
        print(
            f"transfer probe native chunk {i + 1}/{n_chunks} "
            f"full_mean={per_full[-1]:.4f} cache_mean={per_cache[-1]:.4f}",
            flush=True,
        )
    ppl_full = prefix_ppl(torch.cat(nll_full))
    ppl_cache = prefix_ppl(torch.cat(nll_cache))
    native_rel = abs(ppl_full - ppl_cache) / max(abs(ppl_full), 1e-12)
    mapped: dict[str, Any] = {}
    try:
        src_adapter = load_hf(load_model_config(SRC), device="cuda:0", torch_dtype=torch.bfloat16)
        for key in ("12", "1"):
            bundle = load_bundle(features_root() / f"bundle_k{key}")
            weights_dev = _bundle_to_device(bundle, torch.device("cuda:0"))
            nlls = []
            for ids in chunks:
                ids_cpu = ids.reshape(-1)
                grid = _grid_from_ids(src_adapter, ids_cpu[: prefix - 1])
                cache = _mapped_prefix_cache(src_adapter, tgt_adapter, bundle, weights_dev, grid)
                nlls.append(_suffix_nll_with_cache(tgt_model, cache, ids_cpu, prefix))
                del cache
            ppl_m = prefix_ppl(torch.cat(nlls))
            mapped[f"k{key}"] = {
                "transfer_ppl": ppl_m,
                "prefix_ppl_ratio": ppl_m / ppl_full,
                "per_chunk_mean_nll": [float(x.mean()) for x in nlls],
            }
            print(f"transfer probe mapped k={key} ppl={ppl_m:.4f}", flush=True)
        k12 = float(mapped["k12"]["transfer_ppl"])
        k1 = float(mapped["k1"]["transfer_ppl"])
        mapped["k1_k12_identical"] = k12 == k1
    except Exception as exc:  # noqa: BLE001
        mapped = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"transfer probe mapped failed: {mapped['error']}", flush=True)
    scoring_ok = native_rel <= 1e-3
    out = {
        "n_chunks": n_chunks,
        "prefix_tokens": prefix,
        "native_full_ppl": ppl_full,
        "native_cache_ppl": ppl_cache,
        "native_cache_rel": native_rel,
        "native_scoring_ok": scoring_ok,
        "per_chunk_full": per_full,
        "per_chunk_cache": per_cache,
        "mapped": mapped,
        "gpu_probe": gpu_probe(),
        "classification": (
            "cache_scoring_ok_mapper_or_injection" if scoring_ok else "cache_scoring_mismatch"
        ),
    }
    dest = features_root() / "scoring_probe.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, sort_keys=True, default=str) + "\n")
    _commit_features_volume()
    return out


# --------------------------------------------------------------------------- entrypoints


def _gate(root: Path | None = None) -> dict[str, Any] | None:
    from kvport.config import ROOT

    if not injection_oracle_passed(root or ROOT):
        return {
            "blocked": True,
            "reason": "injection oracle not PASS; within-family reproduction is forbidden",
        }
    return None


def _capture_complete(model_key: str, n_docs: int) -> bool:
    return all(
        _doc_path(model_key, i).with_suffix(".json").exists()
        and _doc_path(model_key, i).with_suffix(".safetensors").exists()
        for i in range(n_docs)
    )


def run_within_family_capture(model_key: str, *, root: Path | None = None) -> dict[str, Any]:
    blocked = _gate(root)
    if blocked:
        return blocked
    sign_reproduce_manifest()
    n_docs = load_reproduce_config().train_docs
    if _capture_complete(model_key, n_docs):
        out: dict[str, Any] = {
            "model": model_key,
            "written": 0,
            "skipped_existing": n_docs,
            "n_docs": n_docs,
            "resumed": True,
        }
    else:
        out = capture_calibration(model_key)
    if model_key == TGT:
        out["h0_identity_32b"] = h0_identity_32b()
    out["blocked"] = False
    return out


def write_fit_volume_manifest(out: dict[str, Any]) -> Path:
    """Persist the slim fit output on the features volume so a dead local client still has it."""
    from kvport.cloud.ridge_checks import _jsonable

    dest = features_root() / "within_family_fit.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in _jsonable(out).items() if k not in {"r2_K", "r2_V"}}
    dest.write_text(json.dumps(slim, indent=2, sort_keys=True, default=str) + "\n")
    _commit_features_volume()
    return dest


def run_within_family_fit(*, root: Path | None = None) -> dict[str, Any]:
    blocked = _gate(root)
    if blocked:
        return blocked
    out = fit_reproduction()
    out["blocked"] = False
    try:
        write_fit_volume_manifest(out)
    except Exception as exc:  # noqa: BLE001
        print(f"fit volume manifest write skipped: {exc}", flush=True)
    return out


def run_within_family_standalone(*, root: Path | None = None) -> dict[str, Any]:
    blocked = _gate(root)
    if blocked:
        return blocked
    out = standalone_32b()
    out["blocked"] = False
    return out


def run_within_family_standalone_shard(
    shard_i: int, n_shards: int = EVAL_SHARDS, *, root: Path | None = None
) -> dict[str, Any]:
    blocked = _gate(root)
    if blocked:
        return blocked
    out = standalone_32b_shard(shard_i, n_shards)
    out["blocked"] = False
    return out


def run_within_family_standalone_finalize(
    parts: list[dict[str, Any]], *, root: Path | None = None
) -> dict[str, Any]:
    blocked = _gate(root)
    if blocked:
        return blocked
    out = persist_standalone(merge_standalone_shards(parts))
    out["blocked"] = False
    return out


def run_within_family_transfer(*, root: Path | None = None) -> dict[str, Any]:
    blocked = _gate(root)
    if blocked:
        return blocked
    out = transfer_eval()
    out["blocked"] = False
    return out


def run_within_family_transfer_k(key: str, *, root: Path | None = None) -> dict[str, Any]:
    blocked = _gate(root)
    if blocked:
        return blocked
    out = transfer_eval_k(key)
    out["blocked"] = False
    return out


def run_within_family_transfer_finalize(
    parts: list[dict[str, Any]], *, root: Path | None = None
) -> dict[str, Any]:
    blocked = _gate(root)
    if blocked:
        return blocked
    out = persist_transfer(merge_transfer_shards(parts))
    out["blocked"] = False
    return out


def run_within_family_scoring_probe(
    *, n_chunks: int = 4, root: Path | None = None
) -> dict[str, Any]:
    blocked = _gate(root)
    if blocked:
        return blocked
    out = diagnose_transfer_scoring(n_chunks=n_chunks)
    out["blocked"] = False
    return out
