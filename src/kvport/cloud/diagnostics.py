"""Layer-resolved diagnostics for the frozen ridge (paper figures, not a gate).

Three read-outs per gated direction, on the dev split:
  * ``r2_per_layer``    — R^2 of the ridge's K/V prediction vs the true target
    cache, per receiver layer (pooled over heads/dims/tokens/docs).
  * ``recovery_by_cut`` — suffix-NLL recovery when receiver layers ``[0, cut)``
    use the mapped cache and ``[cut, L)`` use the true (ceiling) cache. cut=0 is
    all-true (≈1.0), cut=L is the full transplant.
  * ``layer_mix``       — is computed locally from the bundle weights, not here.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from torch import Tensor

DIAG_DOCS_R2 = 40
DIAG_DOCS_REC = 20


def run_layer_diag_shard(shard_i: int, n_shards: int = 2) -> dict[str, Any]:
    from kvport.cloud.cross_family import (
        PAIR,
        _doc,
        _read,
        _split_docs,
        eval_past_len,
        gathered_kv,
        reapply_target_rope,
        suffix_floor_nll,
    )
    from kvport.cloud.frozen_eval import features_root_path, verify_frozen_candidate
    from kvport.cloud.within_family import _suffix_nll_full_forward, _suffix_nll_with_cache
    from kvport.config import load_model_config
    from kvport.mappers.apply import apply_layer_kv
    from kvport.mappers.bundle import load_bundle
    from kvport.mappers.features import build_x
    from kvport.model_io.base import load_hf
    from kvport.provenance import default_manifest, validate_manifest

    validate_manifest(default_manifest(gpu_type="A100-80GB"))
    reg = verify_frozen_candidate()
    gated = [(d, mm) for d, mm in PAIR.items() if mm[0] != mm[1]]
    direction, (src_m, tgt_m) = gated[shard_i % len(gated)]
    print(f"diag shard {shard_i}: {direction}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rec = load_hf(load_model_config(tgt_m), device=device.type, torch_dtype=torch.bfloat16)
    model = rec.loaded.model
    dev = next(model.parameters()).device

    stem = reg["bundles"][direction]["stem"]
    bundle = load_bundle(features_root_path() / "bundles" / stem)
    l_t = int(bundle.l_t)
    heads = int(bundle.h_t)
    topk = bundle.topk

    dev_docs = _split_docs("dev")

    # ---- R^2 per layer + activation-based source-layer contribution --------
    ss_res = {"K": np.zeros(l_t), "V": np.zeros(l_t)}
    ss_tot = {"K": np.zeros(l_t), "V": np.zeros(l_t)}
    l_s = (max(max(row) for row in topk) + 1) if topk else int(bundle.k)
    mix_act = {"K": np.zeros((l_t, l_s)), "V": np.zeros((l_t, l_s))}

    def _wblocks(t: int, role: str, j: int) -> torch.Tensor:
        """All heads' weight rows for source-block j: [1024, H*D]."""
        return torch.cat(
            [
                torch.as_tensor(bundle.weights[bundle.key(t, h, role)], device=dev)[
                    j * 1024 : (j + 1) * 1024
                ]
                for h in range(heads)
            ],
            dim=1,
        ).float()

    n_r2 = 0
    for i in dev_docs[:DIAG_DOCS_R2]:
        try:
            src = _read(_doc("dev", src_m, i))
            tgt = _read(_doc("dev", tgt_m, i))
        except FileNotFoundError:
            continue
        gk, gv = gathered_kv(src, tgt, "endpoint")
        gk, gv = gk.to(dev), gv.to(dev)
        true_kv = tgt.kv.to(dev).float()
        t_len = min(int(gk.shape[-2]), int(true_kv.shape[-2]))
        for t in range(l_t):
            layers = topk[t] if topk else list(range(int(gk.shape[0])))[: bundle.k]
            x_k = build_x([gk[s, 0] for s in layers], stride=1)
            x_v = build_x([gv[s, 0] for s in layers], stride=1)
            mk, mv = apply_layer_kv(x_k, x_v, bundle, t, n_heads=heads)
            for role, pred, xr in (("K", mk, x_k), ("V", mv, x_v)):
                p = pred[0, :, :t_len].float()
                y = true_kv[t, 0 if role == "K" else 1, 0, :, :t_len]
                ss_res[role][t] += float(((p - y) ** 2).sum().cpu())
                ss_tot[role][t] += float(((y - y.mean()) ** 2).sum().cpu())
                xf = xr.float()[:t_len]
                for j, s in enumerate(layers):
                    xj = xf[:, j * 1024 : (j + 1) * 1024]
                    inj = xj @ _wblocks(t, role, j)
                    mix_act[role][t, s] += float(inj.pow(2).sum().sqrt().cpu())
        n_r2 += 1
        del src, tgt, gk, gv, true_kv
    r2 = {
        role: [
            (1.0 - ss_res[role][t] / ss_tot[role][t]) if ss_tot[role][t] > 0 else float("nan")
            for t in range(l_t)
        ]
        for role in ("K", "V")
    }
    mix_frac: dict[str, list] = {}
    for role in ("K", "V"):
        m = mix_act[role].copy()
        rs = m.sum(axis=1, keepdims=True)
        m = np.divide(m, rs, out=np.zeros_like(m), where=rs > 0)
        mix_frac[role] = m.tolist()
    print(f"diag {direction}: R^2 done on {n_r2} docs", flush=True)

    # ---- recovery by layer cut ------------------------------------------------
    from kvport.cloud.cross_family import endpoint_mapped_kv

    cuts = sorted({0, *range(2, l_t, 4), l_t})
    nll = {c: {"cand": [], "floor": [], "ceil": []} for c in cuts}
    n_rec = 0
    for i in dev_docs[:DIAG_DOCS_REC]:
        try:
            src = _read(_doc("dev", src_m, i))
            tgt = _read(_doc("dev", tgt_m, i))
        except FileNotFoundError:
            continue
        ids = tgt.grid.token_ids.reshape(-1).to(dev)
        past = eval_past_len(int(ids.shape[0]), int(tgt.kv.shape[-2]))
        if past is None:
            continue
        prefix = past + 1
        nll_ceil = _suffix_nll_full_forward(model, ids, prefix).mean().item()
        step = ids[past:]
        with torch.no_grad():
            out_f = model(step.unsqueeze(0), use_cache=False)
        nll_floor = suffix_floor_nll(out_f.logits[0].float(), step).mean().item()
        del out_f

        gk, gv = gathered_kv(src, tgt, "endpoint")
        mapped_full = endpoint_mapped_kv(tgt, gk.to(dev), gv.to(dev), bundle, dev)
        true_kv = tgt.kv.to(dev)
        for c in cuts:
            mix_kv = true_kv.clone()
            if c > 0:
                mix_kv[:c] = mapped_full[:c].to(mix_kv.dtype)
            cand = reapply_target_rope(replace(tgt, kv=mix_kv[..., :past, :]), rec)
            v = _suffix_nll_with_cache(model, cand, ids, prefix).mean().item()
            nll[c]["cand"].append(v)
            nll[c]["floor"].append(nll_floor)
            nll[c]["ceil"].append(nll_ceil)
        n_rec += 1
        del src, tgt, gk, gv, mapped_full, true_kv

    recovery_by_cut = []
    for c in cuts:
        nc = np.array(nll[c]["cand"])
        nf = np.array(nll[c]["floor"])
        ne = np.array(nll[c]["ceil"])
        gap = float(nf.mean() - ne.mean())
        rec_c = float((nf.mean() - nc.mean()) / gap) if abs(gap) > 1e-6 else float("nan")
        recovery_by_cut.append({"cut": c, "recovery": rec_c, "nll_cand": float(nc.mean())})

    print(f"diag {direction}: recovery done on {n_rec} docs", flush=True)
    payload = {
        "direction": direction,
        "candidate_sha": reg["candidate_sha"],
        "l_t": int(l_t),
        "l_s": int(l_s),
        "n_docs_r2": int(n_r2),
        "n_docs_recovery": int(n_rec),
        "r2_per_layer": {r: [float(x) for x in r2[r]] for r in ("K", "V")},
        "layer_mix_activation": mix_frac,
        "recovery_by_cut": recovery_by_cut,
    }
    # return a plain JSON string — no chance of a stray tensor in the pickle
    return {"json": json.dumps(payload)}


QK_ABLATION_DIRECTION = "qwen3_8b_base_to_llama31_8b"
QK_ABLATION_FIT_DOCS = 100
QK_ABLATION_SEL_DOCS = 40
QK_ABLATION_DEV_DOCS = 40
QK_ABLATION_REC_DOCS = 20
QK_ABLATION_K = 12


def run_qk_norm_ablation_shard(
    fit_docs: int = QK_ABLATION_FIT_DOCS,
    sel_docs: int = QK_ABLATION_SEL_DOCS,
    dev_docs: int = QK_ABLATION_DEV_DOCS,
    rec_docs: int = QK_ABLATION_REC_DOCS,
    k: int = QK_ABLATION_K,
) -> dict[str, Any]:
    """QK-norm ablation: is the ridge mapper's inability to recover a usable Llama K
    from Qwen's K specifically due to QK-norm, or something else?

    Two source features, otherwise identical pipeline, qwen3_8b_base -> llama31_8b,
    endpoint transport:
      * "post" — the normally-cached K (post-QK-norm, pre-RoPE content K), read from
        the existing on-disk capture.
      * "raw"  — K captured via a forward pre-hook on ``k_norm`` (pre-QK-norm,
        pre-RoPE), freshly computed here. See ``capture_raw_k``.

    Layer selection is *re-derived independently for each variant*, not borrowed from
    the frozen bundle: single-source ridge R^2 (fit on ``train``, scored on
    ``selection`` — never ``test``) is computed per (source layer, target layer) for
    post-K, raw-K, and V (V is unaffected by QK-norm, computed once and shared), then
    averaged with V exactly as the production pipeline does
    (``0.5*(r2_K + r2_V)`` -> ``top_k_layers``). This means "post" and "raw" can end up
    picking different source layers — the fairer question is "how well can each
    representation transfer, using its own best layers", not "does raw help at a
    selection frozen for post". K *and* V mappers are then refit per variant on that
    variant's own selected layers (V's fit differs by variant only in the input
    columns it fit against — the target it predicts is identical).

    Scores both variants on held-out dev docs (disjoint from both train and
    selection): per-layer R^2, and suffix-NLL recovery via the existing
    injection/scoring machinery. Also reports each layer's k_norm.weight (gamma)
    uniformity: if gamma is close to a uniform scalar, the only thing QK-norm
    discards is a per-token/head RMS scalar that the post-norm cache never stores;
    that's the piece a receiver-side fix would have to recover, and it explains why
    this is architectural, not a mapper problem.
    """
    from kvport.cloud.capture import _load_texts
    from kvport.cloud.cross_family import (
        HEADS,
        LAMBDA,
        LAYER_DIM,
        PAIR,
        STRIDE,
        _doc,
        _read,
        _split_docs,
        endpoint_mapped_kv,
        eval_past_len,
        gathered_kv,
        reapply_target_rope,
        suffix_floor_nll,
    )
    from kvport.cloud.frozen_eval import verify_frozen_candidate
    from kvport.cloud.within_family import (
        _crop_grid,
        _suffix_nll_full_forward,
        _suffix_nll_with_cache,
    )
    from kvport.config import load_model_config
    from kvport.data.cross_family import load_cross_family_config
    from kvport.mappers.bundle import MapperBundle
    from kvport.mappers.features import build_x
    from kvport.mappers.layer_select import top_k_layers
    from kvport.mappers.ridge import RidgeStats, r2_from_gram, solve_ridge, yty_from_rows
    from kvport.model_io.base import capture_raw_k, load_hf, qk_norm_gamma_stats
    from kvport.provenance import default_manifest, validate_manifest

    validate_manifest(default_manifest(gpu_type="A100-80GB"))
    reg = verify_frozen_candidate()
    direction = QK_ABLATION_DIRECTION
    src_m, tgt_m = PAIR[direction]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src_adapter = load_hf(load_model_config(src_m), device=device.type, torch_dtype=torch.bfloat16)
    tgt_adapter = load_hf(load_model_config(tgt_m), device=device.type, torch_dtype=torch.bfloat16)
    src_model = src_adapter.loaded.model
    model = tgt_adapter.loaded.model
    dev = next(src_model.parameters()).device
    seq_len = load_cross_family_config().target_seq_len
    n_src_layers = load_model_config(src_m).expected_layers
    l_t = load_model_config(tgt_m).expected_layers
    heads = HEADS
    hd = LAYER_DIM // heads

    gamma_stats = qk_norm_gamma_stats(src_model)
    texts = {row["index"]: row["text"] for row in _load_texts()}

    def _checkpoint(phase: str, partial: dict[str, Any]) -> None:
        """Best-effort partial-result write to the volume after each expensive phase,
        so a timeout/cancellation (this job's whole point is running unattended for
        hours) doesn't throw away everything computed so far."""
        from kvport.cloud.capture import _commit
        from kvport.cloud.capture import features_root as cross_family_features_root

        path = cross_family_features_root() / "qk_norm_ablation" / f"checkpoint_{phase}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(partial, indent=2, sort_keys=True, default=str))
        _commit()
        print(f"qk_norm_ablation checkpoint[{phase}] written to {path}", flush=True)

    def _gather_pair(i: int, split: str) -> tuple[Tensor, Tensor, Tensor, Any]:
        src_disk = _read(_doc(split, src_m, i))
        tgt_disk = _read(_doc(split, tgt_m, i))
        grid = src_adapter.tokenize(texts[i])
        if grid.token_ids.shape[-1] > seq_len:
            grid = _crop_grid(grid, seq_len)
        if not torch.equal(grid.token_ids.cpu(), src_disk.grid.token_ids.cpu()):
            raise RuntimeError(f"doc {i}: retokenization mismatch vs stored {src_m} capture")
        ids = grid.token_ids.to(dev)
        raw_k = capture_raw_k(src_model, ids)  # [L_s, H_kv, T, D]
        src_raw = replace(src_disk, kv=src_disk.kv.clone())
        src_raw.kv[:, 0, 0] = raw_k.to(src_raw.kv.dtype).cpu()
        gk_post, gv = gathered_kv(src_disk, tgt_disk, "endpoint")
        gk_raw, _ = gathered_kv(src_raw, tgt_disk, "endpoint")
        return gk_post, gk_raw, gv, tgt_disk

    train_ids = _split_docs("train")[:fit_docs]
    sel_ids = _split_docs("selection")[:sel_docs]
    dev_ids = _split_docs("dev")[:dev_docs]
    rec_ids = set(dev_ids[:rec_docs])

    # ---- Phase 1: single-source R^2 (train Gram -> selection-split score), one
    # RidgeStats(1024, l_t*1024) per source layer, per feature ("post" K, "raw" K,
    # shared V) — this re-derives top-k independently instead of borrowing it. -------
    # Populated as a side effect when processing "train": _gather_pair is the
    # expensive step (a fresh Qwen forward + endpoint alignment per doc), and Phase 2
    # needs the exact same train docs again for both variants. Caching here instead
    # of recomputing cuts train-doc gathering from 3 passes to 1 (previous version
    # timed out at 10800s partway into the second refit because of this).
    train_gather_cache: dict[int, tuple[Tensor, Tensor, Tensor, Any]] = {}

    def _single_source_pass(
        doc_ids: list[int],
        split: str,
        *,
        cache: dict[int, tuple[Tensor, Tensor, Tensor, Any]] | None = None,
    ) -> dict[str, tuple[list[RidgeStats], list[np.ndarray]]]:
        stats = {
            w: [RidgeStats.empty(LAYER_DIM, l_t * LAYER_DIM) for _ in range(n_src_layers)]
            for w in ("post", "raw", "v")
        }
        yty = {
            w: [np.zeros(l_t * LAYER_DIM, dtype=np.float64) for _ in range(n_src_layers)]
            for w in ("post", "raw", "v")
        }
        n_ok = 0
        for i in doc_ids:
            try:
                gk_post, gk_raw, gv, tgt_disk = _gather_pair(i, split)
            except FileNotFoundError:
                continue
            if cache is not None:
                cache[i] = (gk_post, gk_raw, gv, tgt_disk)
            true_k_all = build_x(
                [tgt_disk.kv[t, 0, 0].to(torch.float32) for t in range(l_t)], stride=STRIDE
            )
            true_v_all = build_x(
                [tgt_disk.kv[t, 1, 0].to(torch.float32) for t in range(l_t)], stride=STRIDE
            )
            for which, gk, y in (
                ("post", gk_post, true_k_all),
                ("raw", gk_raw, true_k_all),
                ("v", gv, true_v_all),
            ):
                y_np = y.double().numpy()
                for s in range(n_src_layers):
                    x_s = build_x([gk[s, 0]], stride=STRIDE)
                    n = min(x_s.shape[0], y.shape[0])
                    stats[which][s].add_torch(x_s[:n].to(dev), y[:n].to(dev))
                    yty[which][s] += yty_from_rows(y_np[:n])
            n_ok += 1
            if cache is None:
                del gk_post, gk_raw, gv, tgt_disk
            if n_ok % 20 == 0:
                print(f"qk_norm_ablation single-source {split} docs={n_ok}", flush=True)
        print(f"qk_norm_ablation single-source {split} done n={n_ok}", flush=True)
        return {w: (stats[w], yty[w]) for w in stats}

    train_ss = _single_source_pass(train_ids, "train", cache=train_gather_cache)
    sel_ss = _single_source_pass(sel_ids, "selection")

    def _r2_single_source(which: str) -> np.ndarray:
        train_stats, _ = train_ss[which]  # noqa: F821 - deleted only after the last call
        val_stats, val_yty = sel_ss[which]  # noqa: F821
        r2 = np.zeros((n_src_layers, l_t))
        for s in range(n_src_layers):
            sol = solve_ridge(train_stats[s], LAMBDA, center=True)
            for t in range(l_t):
                cols = np.arange(t * LAYER_DIM, (t + 1) * LAYER_DIM)
                r2[s, t] = float(
                    np.nanmean(
                        r2_from_gram(
                            val_stats[s].select_outputs(cols),
                            val_yty[s][cols],
                            sol.weight[:, cols],
                            sol.bias[cols],
                        )
                    )
                )
        return r2

    r2_k_post_single = _r2_single_source("post")
    r2_k_raw_single = _r2_single_source("raw")
    r2_v_single = _r2_single_source("v")
    r2_mean_post = 0.5 * (r2_k_post_single + r2_v_single)
    r2_mean_raw = 0.5 * (r2_k_raw_single + r2_v_single)
    topk = {"post": top_k_layers(r2_mean_post, k), "raw": top_k_layers(r2_mean_raw, k)}
    layer_overlap = [
        len(set(topk["post"][t]) & set(topk["raw"][t])) / max(len(topk["post"][t]), 1)
        for t in range(l_t)
    ]
    del train_ss, sel_ss
    print("qk_norm_ablation layer selection re-derived for both variants", flush=True)
    _checkpoint(
        "phase1_selection",
        {
            "direction": direction,
            "gamma_stats": gamma_stats,
            "topk_selected": topk,
            "layer_selection_overlap_by_target": [float(x) for x in layer_overlap],
            "layer_selection_overlap_mean": float(np.mean(layer_overlap)),
            "r2_single_source_selection": {
                "post": r2_k_post_single.tolist(),
                "raw": r2_k_raw_single.tolist(),
                "v": r2_v_single.tolist(),
            },
        },
    )

    # ---- Phase 2: refit K and V per variant on that variant's own top-k layers -----
    def _fit_variant(which_k: str) -> tuple[MapperBundle, list[Any]]:
        sel = topk[which_k]
        fit_k = [RidgeStats.empty(len(sel[t]) * LAYER_DIM, LAYER_DIM) for t in range(l_t)]
        fit_v = [RidgeStats.empty(len(sel[t]) * LAYER_DIM, LAYER_DIM) for t in range(l_t)]
        n_ok = 0
        for gk_post, gk_raw, gv, tgt_disk in train_gather_cache.values():
            gk = gk_post if which_k == "post" else gk_raw
            true_k = tgt_disk.kv[:, 0, 0].to(torch.float32)
            true_v = tgt_disk.kv[:, 1, 0].to(torch.float32)
            for t in range(l_t):
                layers = sel[t]
                yk = build_x([true_k[t]], stride=STRIDE)
                yv = build_x([true_v[t]], stride=STRIDE)
                xk = build_x([gk[s, 0] for s in layers], stride=STRIDE)
                xv = build_x([gv[s, 0] for s in layers], stride=STRIDE)
                nk = min(xk.shape[0], yk.shape[0])
                nv = min(xv.shape[0], yv.shape[0])
                fit_k[t].add_torch(xk[:nk].to(dev), yk[:nk].to(dev))
                fit_v[t].add_torch(xv[:nv].to(dev), yv[:nv].to(dev))
            n_ok += 1
        print(
            f"qk_norm_ablation refit[{which_k}] done on {n_ok} train docs (cached gather)",
            flush=True,
        )
        sol_k = [solve_ridge(fit_k[t], LAMBDA, center=True) for t in range(l_t)]
        sol_v = [solve_ridge(fit_v[t], LAMBDA, center=True) for t in range(l_t)]
        b = MapperBundle(topk=sel, lambda_=LAMBDA, transport="endpoint", k=k, l_t=l_t, h_t=heads)
        for t in range(l_t):
            for h in range(heads):
                lo, hi = h * hd, (h + 1) * hd
                b.add(t, h, "K", sol_k[t].weight[:, lo:hi], sol_k[t].bias[lo:hi])
                b.add(t, h, "V", sol_v[t].weight[:, lo:hi], sol_v[t].bias[lo:hi])
        return b, sol_k

    bundle_post, sol_k_post = _fit_variant("post")
    _checkpoint(
        "phase2_refit_post",
        {"direction": direction, "topk_selected": topk, "status": "post variant refit done"},
    )
    bundle_raw, sol_k_raw = _fit_variant("raw")
    _checkpoint(
        "phase2_refit_raw",
        {"direction": direction, "topk_selected": topk, "status": "both variants refit done"},
    )
    bundles = {"post": bundle_post, "raw": bundle_raw}
    sol_k = {"post": sol_k_post, "raw": sol_k_raw}
    train_gather_cache.clear()

    # ---- Phase 3: score both variants on held-out dev docs ------------------------
    dev_k_stats = {
        w: [RidgeStats.empty(len(topk[w][t]) * LAYER_DIM, LAYER_DIM) for t in range(l_t)]
        for w in ("post", "raw")
    }
    dev_k_yty = {
        w: [np.zeros(LAYER_DIM, dtype=np.float64) for _ in range(l_t)] for w in ("post", "raw")
    }
    rec_scores: dict[str, list[float]] = {"post": [], "raw": [], "floor": [], "ceil": []}
    n_dev = 0
    n_rec = 0
    for i in dev_ids:
        try:
            gk_post, gk_raw, gv, tgt_disk = _gather_pair(i, "dev")
        except FileNotFoundError:
            continue
        true_k = tgt_disk.kv[:, 0, 0].to(torch.float32)
        for which, gk in (("post", gk_post), ("raw", gk_raw)):
            for t in range(l_t):
                layers = topk[which][t]
                y = build_x([true_k[t]], stride=1)
                x = build_x([gk[s, 0] for s in layers], stride=1)
                n = min(x.shape[0], y.shape[0])
                y_np = y[:n].double().numpy()
                dev_k_stats[which][t].add_torch(x[:n].to(dev), y[:n].to(dev))
                dev_k_yty[which][t] += yty_from_rows(y_np)
        n_dev += 1

        if i in rec_ids:
            ids = tgt_disk.grid.token_ids.reshape(-1).to(dev)
            past = eval_past_len(int(ids.shape[0]), int(tgt_disk.kv.shape[-2]))
            if past is not None:
                prefix = past + 1
                nll_ceil = _suffix_nll_full_forward(model, ids, prefix).mean().item()
                step = ids[past:]
                with torch.no_grad():
                    out_f = model(step.unsqueeze(0), use_cache=False)
                nll_floor = suffix_floor_nll(out_f.logits[0].float(), step).mean().item()
                del out_f
                for which, gk in (("post", gk_post), ("raw", gk_raw)):
                    mapped_full = endpoint_mapped_kv(
                        tgt_disk, gk.to(dev), gv.to(dev), bundles[which], dev
                    )
                    cand = reapply_target_rope(
                        replace(tgt_disk, kv=mapped_full[..., :past, :]), tgt_adapter
                    )
                    v = _suffix_nll_with_cache(model, cand, ids, prefix).mean().item()
                    rec_scores[which].append(v)
                rec_scores["floor"].append(nll_floor)
                rec_scores["ceil"].append(nll_ceil)
                n_rec += 1
        del gk_post, gk_raw, gv, tgt_disk, true_k
        if n_dev % 20 == 0:
            print(f"qk_norm_ablation dev docs={n_dev} rec={n_rec}", flush=True)
    print(f"qk_norm_ablation dev done on {n_dev} docs, recovery on {n_rec}", flush=True)

    r2_per_layer = {
        which: [
            float(
                np.nanmean(
                    r2_from_gram(
                        dev_k_stats[which][t],
                        dev_k_yty[which][t],
                        sol_k[which][t].weight,
                        sol_k[which][t].bias,
                    )
                )
            )
            for t in range(l_t)
        ]
        for which in ("post", "raw")
    }

    def _recovery(which: str) -> float | None:
        if not rec_scores[which] or not rec_scores["floor"]:
            return None
        nc = np.array(rec_scores[which])
        nf = np.array(rec_scores["floor"])
        ne = np.array(rec_scores["ceil"])
        gap = float(nf.mean() - ne.mean())
        return float((nf.mean() - nc.mean()) / gap) if abs(gap) > 1e-6 else None

    payload = {
        "direction": direction,
        "candidate_sha": reg["candidate_sha"],
        "l_t": int(l_t),
        "k": int(k),
        "n_docs_train": int(fit_docs),
        "n_docs_selection": int(sel_docs),
        "n_docs_dev": int(n_dev),
        "n_docs_recovery": int(n_rec),
        "gamma_stats": gamma_stats,
        "topk_selected": {w: topk[w] for w in ("post", "raw")},
        "layer_selection_overlap_by_target": [float(x) for x in layer_overlap],
        "layer_selection_overlap_mean": float(np.mean(layer_overlap)),
        "r2_single_source_selection": {
            "post": r2_k_post_single.tolist(),
            "raw": r2_k_raw_single.tolist(),
            "v": r2_v_single.tolist(),
        },
        "r2_per_layer": r2_per_layer,
        "r2_mean": {which: float(np.nanmean(r2_per_layer[which])) for which in ("post", "raw")},
        "recovery": {which: _recovery(which) for which in ("post", "raw")},
        "nll_floor_mean": float(np.mean(rec_scores["floor"])) if rec_scores["floor"] else None,
        "nll_ceil_mean": float(np.mean(rec_scores["ceil"])) if rec_scores["ceil"] else None,
    }
    out = json.dumps(payload, indent=2, sort_keys=True)

    # Persist to the volume, not just the return value: this job can run detached
    # (`modal run -d`), which survives the client disconnecting but means nothing
    # local is around to catch the return value if the caller isn't watching.
    from kvport.cloud.capture import _commit
    from kvport.cloud.capture import features_root as cross_family_features_root

    result_path = cross_family_features_root() / "qk_norm_ablation" / "result.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(out)
    _commit()
    print(
        f"qk_norm_ablation: wrote result to volume at {result_path} "
        f"(retrieve with `modal volume get kvport-features "
        f"{result_path.relative_to(result_path.parents[2])}`)",
        flush=True,
    )
    print(
        "qk_norm_ablation headline: "
        f"r2_mean post={payload['r2_mean']['post']:.4f} raw={payload['r2_mean']['raw']:.4f}; "
        f"recovery post={payload['recovery']['post']} raw={payload['recovery']['raw']}",
        flush=True,
    )
    return {"json": out}


ROPE_DIAG_PREFIX_LENS = (32, 128, 256, 512, 768, 850, 900, 950, 1000, 1015, 1023)
ROPE_DIAG_DOCS = 30
ROPE_DIAG_SCORED_TOKENS = 2


def run_rope_position_diag_shard(
    n_docs: int = ROPE_DIAG_DOCS,
    prefix_lens: tuple[int, ...] = ROPE_DIAG_PREFIX_LENS,
) -> dict[str, Any]:
    """RoPE theta-mismatch diagnostic: does cross-family recovery degrade *faster with
    transplanted-cache length* for the direction whose source model has a different
    native rotation frequency than the receiver?

    Why not just "reapply the receiver's rotation using the other model's theta":
    that would rotate the injected K differently from how the receiver's *own* live Q
    vectors get rotated in the same forward pass (Q always uses the receiver's real
    rotary_emb) — breaking the very Q/K rotation-consistency RoPE's relative-position
    identity depends on, which would confound any result with a guaranteed geometric
    mismatch rather than isolating the hypothesis. That's not a valid test.

    What's actually testable without touching RoPE application at all: a rotation-
    frequency mismatch should accumulate with position — the further into a document a
    transplanted cache extends, the more the two models' native rotation schedules
    have diverged in accumulated phase. So this sweeps how much of each dev doc's KV
    cache gets transplanted (``prefix_lens``, via ``eval_past_len``'s existing
    ``max_prefix``) before scoring next-token NLL, for BOTH gated directions using
    their existing frozen bundles (no refit, no new capture — cheap). If Qwen->Llama's
    recovery falls off with length faster than Llama->Qwen's, that implicates a
    RoPE-frequency effect; if both degrade similarly (or not at all), it doesn't.
    """
    from kvport.cloud.cross_family import (
        PAIR,
        _doc,
        _read,
        _split_docs,
        endpoint_mapped_kv,
        eval_past_len,
        gathered_kv,
        reapply_target_rope,
        suffix_floor_nll,
    )
    from kvport.cloud.frozen_eval import features_root_path, verify_frozen_candidate
    from kvport.cloud.within_family import _suffix_nll_full_forward, _suffix_nll_with_cache
    from kvport.config import load_model_config
    from kvport.mappers.grid import CONTROL_DIRECTIONS, bundle_stem
    from kvport.model_io.base import load_hf
    from kvport.provenance import default_manifest, validate_manifest

    validate_manifest(default_manifest(gpu_type="A100-80GB"))
    reg = verify_frozen_candidate()
    gated = [(d, mm) for d, mm in PAIR.items() if mm[0] != mm[1]]
    # Same-model controls (no cross-family gap at all): if Qwen->Llama's long-range
    # collapse also shows up here, it's an intrinsic property of that receiver's own
    # RoPE composition, not something specific to a cross-family theta mismatch.
    controls = [(d, PAIR[d]) for d in CONTROL_DIRECTIONS]
    dev_docs = _split_docs("dev")[:n_docs]

    results: dict[str, Any] = {}
    for direction, (src_m, tgt_m) in gated + controls:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rec = load_hf(load_model_config(tgt_m), device=device.type, torch_dtype=torch.bfloat16)
        model = rec.loaded.model
        dev = next(model.parameters()).device

        from kvport.mappers.bundle import load_bundle

        stem = (
            reg["bundles"][direction]["stem"]
            if direction in reg["bundles"]
            else bundle_stem(direction, "endpoint", 12)
        )
        bundle = load_bundle(features_root_path() / "bundles" / stem)

        by_len: dict[int, dict[str, list[float]]] = {
            p: {"cand": [], "floor": [], "ceil": []} for p in prefix_lens
        }
        n_ok = 0
        for i in dev_docs:
            try:
                src = _read(_doc("dev", src_m, i))
                tgt = _read(_doc("dev", tgt_m, i))
            except FileNotFoundError:
                continue
            gk, gv = gathered_kv(src, tgt, "endpoint")
            mapped_full = endpoint_mapped_kv(tgt, gk.to(dev), gv.to(dev), bundle, dev)
            ids_full = tgt.grid.token_ids.reshape(-1).to(dev)
            for p in prefix_lens:
                past = eval_past_len(int(ids_full.shape[0]), int(tgt.kv.shape[-2]), max_prefix=p)
                if past is None:
                    continue
                prefix = past + 1
                # Fix the SCORED window to a constant few tokens regardless of transplant
                # length p — otherwise a small p also means "score ~990 remaining tokens"
                # while a large p means "score ~1 token", conflating cache length with
                # task difficulty and making the recovery-vs-length curve uninterpretable.
                end = min(int(ids_full.shape[0]), past + ROPE_DIAG_SCORED_TOKENS)
                ids = ids_full[:end]
                nll_ceil = _suffix_nll_full_forward(model, ids, prefix).mean().item()
                step = ids[past:]
                with torch.no_grad():
                    out_f = model(step.unsqueeze(0), use_cache=False)
                nll_floor = suffix_floor_nll(out_f.logits[0].float(), step).mean().item()
                del out_f
                cand = reapply_target_rope(replace(tgt, kv=mapped_full[..., :past, :]), rec)
                v = _suffix_nll_with_cache(model, cand, ids, prefix).mean().item()
                by_len[p]["cand"].append(v)
                by_len[p]["floor"].append(nll_floor)
                by_len[p]["ceil"].append(nll_ceil)
            n_ok += 1
            del src, tgt, gk, gv, mapped_full
            if n_ok % 10 == 0:
                print(f"rope_position_diag {direction}: docs={n_ok}", flush=True)
        print(f"rope_position_diag {direction}: done on {n_ok} docs", flush=True)

        recovery_by_len = []
        for p in prefix_lens:
            nc = np.array(by_len[p]["cand"])
            nf = np.array(by_len[p]["floor"])
            ne = np.array(by_len[p]["ceil"])
            if nc.size == 0:
                recovery_by_len.append({"prefix_len": p, "recovery": None, "n": 0})
                continue
            gap = float(nf.mean() - ne.mean())
            rec_p = float((nf.mean() - nc.mean()) / gap) if abs(gap) > 1e-6 else None
            # Per-doc breakdown, so a pooled mean can't hide "1-2 catastrophic docs"
            # behind "broad collapse" (or vice versa). Per-doc recovery is dropped
            # (NaN) when that doc's own floor-ceil gap is too small to normalize by.
            doc_gap = nf - ne
            with np.errstate(invalid="ignore", divide="ignore"):
                doc_rec = np.where(np.abs(doc_gap) > 1e-6, (nf - nc) / doc_gap, np.nan)
            valid = doc_rec[~np.isnan(doc_rec)]
            per_doc_summary = (
                {
                    "median": float(np.median(valid)),
                    "p25": float(np.percentile(valid, 25)),
                    "p75": float(np.percentile(valid, 75)),
                    "min": float(valid.min()),
                    "max": float(valid.max()),
                    "n_valid": int(valid.size),
                }
                if valid.size
                else None
            )
            recovery_by_len.append(
                {
                    "prefix_len": p,
                    "recovery": rec_p,
                    "n": int(nc.size),
                    "per_doc_recovery_summary": per_doc_summary,
                    "per_doc": [
                        {"floor": float(f), "cand": float(c), "ceil": float(e)}
                        for f, c, e in zip(nf.tolist(), nc.tolist(), ne.tolist(), strict=True)
                    ],
                }
            )

        results[direction] = {"n_docs": n_ok, "recovery_by_prefix_len": recovery_by_len}
        del rec, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "candidate_sha": reg["candidate_sha"],
        "prefix_lens": list(prefix_lens),
        "directions": results,
    }
    out = json.dumps(payload, indent=2, sort_keys=True)

    from kvport.cloud.capture import _commit
    from kvport.cloud.capture import features_root as cross_family_features_root

    result_path = cross_family_features_root() / "rope_position_diag" / "result.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(out)
    _commit()
    print(f"rope_position_diag: wrote result to volume at {result_path}", flush=True)
    for direction, row in results.items():
        curve = [(r["prefix_len"], r["recovery"]) for r in row["recovery_by_prefix_len"]]
        print(
            f"rope_position_diag headline [{direction}]: recovery_by_prefix_len={curve}", flush=True
        )
    return {"json": out}


ROPE_NATIVE_ANCHOR_PREFIX_LENS = (950, 1000, 1015, 1023)
ROPE_NATIVE_ANCHOR_KS = (0, 8, 32, 128)


def _recovery_with_per_doc(nc: np.ndarray, nf: np.ndarray, ne: np.ndarray) -> dict[str, Any]:
    """Pooled-mean recovery plus a per-doc summary (median/IQR/min/max), so a
    pooled mean can't hide a couple of catastrophic docs behind broad collapse or
    vice versa. Per-doc recovery is dropped (NaN) when that doc's own floor-ceil
    gap is too small to normalize by."""
    gap = float(nf.mean() - ne.mean())
    rec_p = float((nf.mean() - nc.mean()) / gap) if abs(gap) > 1e-6 else None
    doc_gap = nf - ne
    with np.errstate(invalid="ignore", divide="ignore"):
        doc_rec = np.where(np.abs(doc_gap) > 1e-6, (nf - nc) / doc_gap, np.nan)
    valid = doc_rec[~np.isnan(doc_rec)]
    per_doc_summary = (
        {
            "median": float(np.median(valid)),
            "p25": float(np.percentile(valid, 25)),
            "p75": float(np.percentile(valid, 75)),
            "min": float(valid.min()),
            "max": float(valid.max()),
            "n_valid": int(valid.size),
        }
        if valid.size
        else None
    )
    return {"recovery": rec_p, "n": int(nc.size), "per_doc_recovery_summary": per_doc_summary}


def run_rope_native_anchor_diag_shard(
    n_docs: int = ROPE_DIAG_DOCS,
    prefix_lens: tuple[int, ...] = ROPE_NATIVE_ANCHOR_PREFIX_LENS,
    ks: tuple[int, ...] = ROPE_NATIVE_ANCHOR_KS,
) -> dict[str, Any]:
    """Isolates "large transplanted position" from "zero native context right
    before the scored window" — the confound ``run_rope_position_diag_shard``
    cannot resolve on its own (it always transplants/maps 100% of the past cache,
    at every length), and which ``main.tex``'s RoPE-asymmetry section explicitly
    defers as future work.

    At each of the (already-collapsed, per ``run_rope_position_diag_shard``)
    prefix lengths, splices the last ``k`` cache positions immediately before the
    scored window back to the receiver's own real (native, un-mapped)
    content-space cache — ``tgt.kv`` — instead of the fully cross-family-mapped
    one, for k in ``ks``. k=0 must reproduce ``run_rope_position_diag_shard``'s
    existing number at that prefix length exactly (same computation, same
    frozen bundle) — a correctness check on the splice, not just a new datapoint.

    If recovery snaps back toward ~1.0 with even a small native anchor (k=8 or
    32), the cliff is really about needing *some* real recent context — a
    boundary/recency artifact — not a smooth function of accumulated RoPE
    rotation reaching everywhere. If it stays collapsed even with a native
    anchor immediately before the scored window, that directly supports the
    RoPE-theta rotation-of-residual-error mechanism (and rules out the
    boundary-artifact alternative).
    """
    from kvport.cloud.cross_family import (
        PAIR,
        _doc,
        _read,
        _split_docs,
        endpoint_mapped_kv,
        eval_past_len,
        gathered_kv,
        reapply_target_rope,
        suffix_floor_nll,
    )
    from kvport.cloud.frozen_eval import features_root_path, verify_frozen_candidate
    from kvport.cloud.within_family import _suffix_nll_full_forward, _suffix_nll_with_cache
    from kvport.config import load_model_config
    from kvport.mappers.grid import bundle_stem
    from kvport.model_io.base import load_hf
    from kvport.provenance import default_manifest, validate_manifest

    validate_manifest(default_manifest(gpu_type="A100-80GB"))
    reg = verify_frozen_candidate()
    gated = [(d, mm) for d, mm in PAIR.items() if mm[0] != mm[1]]
    dev_docs = _split_docs("dev")[:n_docs]

    results: dict[str, Any] = {}
    for direction, (src_m, tgt_m) in gated:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rec = load_hf(load_model_config(tgt_m), device=device.type, torch_dtype=torch.bfloat16)
        model = rec.loaded.model
        dev = next(model.parameters()).device

        from kvport.mappers.bundle import load_bundle

        stem = (
            reg["bundles"][direction]["stem"]
            if direction in reg["bundles"]
            else bundle_stem(direction, "endpoint", 12)
        )
        bundle = load_bundle(features_root_path() / "bundles" / stem)

        by_len: dict[int, dict[int, dict[str, list[float]]]] = {
            p: {k: {"cand": [], "floor": [], "ceil": []} for k in ks} for p in prefix_lens
        }
        n_ok = 0
        for i in dev_docs:
            try:
                src = _read(_doc("dev", src_m, i))
                tgt = _read(_doc("dev", tgt_m, i))
            except FileNotFoundError:
                continue
            gk, gv = gathered_kv(src, tgt, "endpoint")
            mapped_full = endpoint_mapped_kv(tgt, gk.to(dev), gv.to(dev), bundle, dev)
            native_full = tgt.kv.to(dev)
            ids_full = tgt.grid.token_ids.reshape(-1).to(dev)
            for p in prefix_lens:
                past = eval_past_len(int(ids_full.shape[0]), int(tgt.kv.shape[-2]), max_prefix=p)
                if past is None:
                    continue
                prefix = past + 1
                end = min(int(ids_full.shape[0]), past + ROPE_DIAG_SCORED_TOKENS)
                ids = ids_full[:end]
                nll_ceil = _suffix_nll_full_forward(model, ids, prefix).mean().item()
                step = ids[past:]
                with torch.no_grad():
                    out_f = model(step.unsqueeze(0), use_cache=False)
                nll_floor = suffix_floor_nll(out_f.logits[0].float(), step).mean().item()
                del out_f
                for k in ks:
                    k_eff = min(k, past)
                    spliced = mapped_full[..., :past, :].clone()
                    if k_eff > 0:
                        spliced[..., past - k_eff : past, :] = native_full[
                            ..., past - k_eff : past, :
                        ].to(spliced.dtype)
                    cand = reapply_target_rope(replace(tgt, kv=spliced), rec)
                    v = _suffix_nll_with_cache(model, cand, ids, prefix).mean().item()
                    by_len[p][k]["cand"].append(v)
                    by_len[p][k]["floor"].append(nll_floor)
                    by_len[p][k]["ceil"].append(nll_ceil)
            n_ok += 1
            del src, tgt, gk, gv, mapped_full, native_full
            if n_ok % 10 == 0:
                print(f"rope_native_anchor_diag {direction}: docs={n_ok}", flush=True)
        print(f"rope_native_anchor_diag {direction}: done on {n_ok} docs", flush=True)

        recovery_by_len = []
        for p in prefix_lens:
            by_k = []
            for k in ks:
                nc = np.array(by_len[p][k]["cand"])
                nf = np.array(by_len[p][k]["floor"])
                ne = np.array(by_len[p][k]["ceil"])
                if nc.size == 0:
                    by_k.append({"k": k, "recovery": None, "n": 0})
                    continue
                by_k.append(
                    {
                        "k": k,
                        **_recovery_with_per_doc(nc, nf, ne),
                        "per_doc": [
                            {"floor": float(f), "cand": float(c), "ceil": float(e)}
                            for f, c, e in zip(nf.tolist(), nc.tolist(), ne.tolist(), strict=True)
                        ],
                    }
                )
            recovery_by_len.append({"prefix_len": p, "by_k": by_k})

        results[direction] = {"n_docs": n_ok, "recovery_by_prefix_len": recovery_by_len}
        del rec, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "candidate_sha": reg["candidate_sha"],
        "prefix_lens": list(prefix_lens),
        "ks": list(ks),
        "directions": results,
    }
    out = json.dumps(payload, indent=2, sort_keys=True)

    from kvport.cloud.capture import _commit
    from kvport.cloud.capture import features_root as cross_family_features_root

    result_path = cross_family_features_root() / "rope_native_anchor_diag" / "result.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(out)
    _commit()
    print(f"rope_native_anchor_diag: wrote result to volume at {result_path}", flush=True)
    for direction, row in results.items():
        for pr in row["recovery_by_prefix_len"]:
            curve = [(bk["k"], bk["recovery"]) for bk in pr["by_k"]]
            print(
                f"rope_native_anchor_diag headline [{direction}] "
                f"prefix_len={pr['prefix_len']}: recovery_by_k={curve}",
                flush=True,
            )
    return {"json": out}
