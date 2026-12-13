"""Locate transfer loss by layer band, suffix window and source checkpoint."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from kvport.cloud.capture import SRC, features_root
from kvport.cloud.cross_family import (
    PAIR,
    _doc,
    _read,
    _reload,
    _split_docs,
    bundle_stem,
    eval_past_len,
    map_endpoint_kv,
    reapply_target_rope,
    suffix_floor_nll,
)
from kvport.data.gathers import gathered_kv
from kvport.evaluation.diagnosis import (
    WINDOWS,
    layer_bands,
    mix_layer_band,
    mix_position_window,
    render_layer_band_report,
)
from kvport.mappers.layer_select import refuse_test_split

LAYER_BAND_SHARDS = 4
LAYER_BAND_DOCS = 16
D3_N_DOCS = 8
INSTRUCT = "qwen3_8b"


def run_layer_band_window_shard(shard_i: int, n_shards: int = LAYER_BAND_SHARDS) -> dict[str, Any]:
    """D1 layer-band + D2 suffix-window on a doc shard. Both cross-family directions."""
    from kvport.cloud.within_family import _suffix_nll_full_forward, _suffix_nll_with_cache
    from kvport.config import load_model_config
    from kvport.mappers.bundle import load_bundle
    from kvport.model_io.base import load_hf

    refuse_test_split("dev")
    _reload()
    dev_ids = _split_docs("dev")[:LAYER_BAND_DOCS]
    idxs = [i for i in dev_ids if i % max(n_shards - 1, 1) == shard_i]
    rows: list[dict[str, Any]] = []
    if not idxs:
        return {"shard": shard_i, "task": "d1d2", "rows": rows, "n": 0}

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

    for i in idxs:
        for direction, (src_m, tgt_m) in PAIR.items():
            src = _read(_doc("dev", src_m, i))
            tgt = _read(_doc("dev", tgt_m, i))
            rec = adapter(tgt_m)
            model = rec.loaded.model
            ids = tgt.grid.token_ids.reshape(-1)
            past = eval_past_len(int(ids.shape[0]), int(tgt.kv.shape[-2]))
            if past is None:
                continue
            prefix = past + 1
            dev = next(model.parameters()).device
            ids_d = ids.to(dev)
            nll_ceil = float(_suffix_nll_full_forward(model, ids_d, prefix).mean())
            native = reapply_target_rope(replace(tgt, kv=tgt.kv[..., :past, :].to(dev)), rec)
            nll_native = float(_suffix_nll_with_cache(model, native, ids_d, prefix).mean())
            stem = features_root() / "bundles" / bundle_stem(direction, "endpoint", 12)
            bundle_ok = stem.with_suffix(".json").exists()
            if not bundle_ok:
                continue
            bundle = load_bundle(stem)
            mapped_full = map_endpoint_kv(src, tgt, bundle, device=dev)
            full = reapply_target_rope(replace(tgt, kv=mapped_full[..., :past, :]), rec)
            nll_full = float(_suffix_nll_with_cache(model, full, ids_d, prefix).mean())
            n_layers = int(tgt.kv.shape[0])
            for start, end in layer_bands(n_layers):
                hybrid = mix_layer_band(
                    tgt.kv.to(dev)[..., :past, :], mapped_full[..., :past, :], start, end
                )
                cand = reapply_target_rope(replace(tgt, kv=hybrid), rec)
                rows.append(
                    {
                        "doc": i,
                        "direction": direction,
                        "condition": f"d1_band_{start}_{end}",
                        "nll_cand": float(
                            _suffix_nll_with_cache(model, cand, ids_d, prefix).mean()
                        ),
                        "nll_full": nll_full,
                        "nll_native": nll_native,
                        "nll_ceil": nll_ceil,
                    }
                )
            for win in WINDOWS:
                n = min(win, past)
                hybrid = mix_position_window(
                    tgt.kv.to(dev)[..., :past, :], mapped_full[..., :past, :], n
                )
                cand = reapply_target_rope(replace(tgt, kv=hybrid), rec)
                rows.append(
                    {
                        "doc": i,
                        "direction": direction,
                        "condition": f"d2_last_{win}",
                        "nll_cand": float(
                            _suffix_nll_with_cache(model, cand, ids_d, prefix).mean()
                        ),
                        "nll_full": nll_full,
                        "nll_native": nll_native,
                        "nll_ceil": nll_ceil,
                    }
                )
        print(f"layer-bands d1d2 shard {shard_i} doc {i}", flush=True)
    return {"shard": shard_i, "task": "d1d2", "rows": rows, "n": len(rows)}


def run_instruct_source_check() -> dict[str, Any]:
    """Same-family Qwen3-8B-Base → Qwen3-8B identity full path (gather + copy + RoPE)."""
    from kvport.cloud.capture import _load_texts, _strip_k
    from kvport.cloud.within_family import _suffix_nll_full_forward, _suffix_nll_with_cache
    from kvport.config import load_model_config
    from kvport.data.cross_family import load_cross_family_config
    from kvport.model_io.base import load_hf

    refuse_test_split("dev")
    _reload()
    texts = _load_texts()
    dev_ids = _split_docs("dev")[:D3_N_DOCS]
    device_s = "cuda" if torch.cuda.is_available() else "cpu"
    tgt_ad = load_hf(load_model_config(INSTRUCT), device=device_s, torch_dtype=torch.bfloat16)
    seq_len = load_cross_family_config().target_seq_len
    model = tgt_ad.loaded.model
    dev = next(model.parameters()).device
    rows: list[dict[str, Any]] = []
    for i in dev_ids:
        src = _read(_doc("dev", SRC, i))
        row = texts[i]
        grid = tgt_ad.tokenize(str(row["text"]))
        if grid.token_ids.shape[-1] > seq_len:
            from kvport.cloud.within_family import _crop_grid

            grid = _crop_grid(grid, seq_len)
        with torch.no_grad():
            captured = tgt_ad.capture(grid)
            stripped = _strip_k(captured, tgt_ad)
        tgt = replace(captured, kv=stripped.cpu(), rope_applied=False)
        ids = tgt.grid.token_ids.reshape(-1)
        past = eval_past_len(int(ids.shape[0]), int(tgt.kv.shape[-2]))
        if past is None:
            continue
        prefix = past + 1
        ids_d = ids.to(dev)
        nll_ceil = float(_suffix_nll_full_forward(model, ids_d, prefix).mean())
        native = reapply_target_rope(replace(tgt, kv=tgt.kv[..., :past, :].to(dev)), tgt_ad)
        nll_native = float(_suffix_nll_with_cache(model, native, ids_d, prefix).mean())
        gk, gv = gathered_kv(src, tgt, "endpoint")
        mapped = tgt.kv.to(dev).clone()
        n_copy = min(int(gk.shape[0]), int(mapped.shape[0]))
        t_map = min(int(gk.shape[-2]), int(mapped.shape[-2]), past)
        mapped[:n_copy, 0, :, :, :t_map] = gk[:n_copy, :, :, :t_map].to(
            device=dev, dtype=mapped.dtype
        )
        mapped[:n_copy, 1, :, :, :t_map] = gv[:n_copy, :, :, :t_map].to(
            device=dev, dtype=mapped.dtype
        )
        cand = reapply_target_rope(replace(tgt, kv=mapped[..., :past, :]), tgt_ad)
        nll_cand = float(_suffix_nll_with_cache(model, cand, ids_d, prefix).mean())
        step = ids_d[past:]
        with torch.no_grad():
            out_f = model(step.unsqueeze(0), use_cache=False)
        nll_floor = float(suffix_floor_nll(out_f.logits[0].float(), step).mean())
        rows.append(
            {
                "doc": i,
                "direction": f"{SRC}_to_{INSTRUCT}",
                "condition": "d3_identity_full_path",
                "nll_cand": nll_cand,
                "nll_native": nll_native,
                "nll_ceil": nll_ceil,
                "nll_floor": nll_floor,
            }
        )
        print(f"layer-bands d3 doc {i}", flush=True)
    n = len(rows)
    mean_nat = sum(r["nll_native"] - r["nll_ceil"] for r in rows) / max(n, 1)
    mean_gap = sum(r["nll_cand"] - r["nll_floor"] for r in rows) / max(n, 1)
    credible = n > 0 and abs(mean_nat) < 0.25 and mean_gap < 0.0
    return {
        "shard": 3,
        "task": "d3",
        "rows": rows,
        "n": n,
        "d3": {
            "status": "ok" if n else "EMPTY",
            "n": n,
            "mean_native_minus_ceil": mean_nat,
            "mean_cand_minus_floor": mean_gap,
            "d3_credible": bool(credible),
        },
    }


def run_layer_bands_shard(shard_i: int, n_shards: int = LAYER_BAND_SHARDS) -> dict[str, Any]:
    if shard_i == n_shards - 1:
        return run_instruct_source_check()
    return run_layer_band_window_shard(shard_i, n_shards)


def run_layer_bands_finalize(
    parts: list[dict[str, Any]], *, repo: Path | None = None
) -> dict[str, Any]:
    from kvport.config import ROOT

    repo = repo or ROOT
    rows: list[dict[str, Any]] = []
    d3: dict[str, Any] | None = None
    for part in parts:
        rows.extend(part.get("rows") or [])
        if part.get("task") == "d3":
            d3 = part.get("d3")
    text = render_layer_band_report(rows=rows, d3=d3)
    dest = repo / "artifacts/reports/layer_bands.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)
    out = {"n_rows": len(rows), "d3": d3, "report": str(dest)}
    (repo / "artifacts/manifests/layer_bands.json").write_text(
        __import__("json").dumps(out, indent=2, default=str) + "\n"
    )
    return out
