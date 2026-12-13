"""Ridge sufficient statistics and same-model GPU checks. Refuses unless the injection
oracle passed."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from kvport.evaluation.gates import read_report_status
from kvport.mappers.apply import apply_layer
from kvport.mappers.bundle import MapperBundle
from kvport.mappers.ridge import RidgeStats, solve_ridge
from kvport.metrics.distribution import dist_metrics


def injection_oracle_passed(root: Path) -> bool:
    """True iff the signed injection-oracle report is PASS, or H0 is PASS when the report is absent.

    ``artifacts/reports/*.md`` is gitignored; Modal and a fresh clone still need a
    gate. The signed report wins when present so a FAIL file cannot be overridden
    by a stale register.
    """
    path = root / "artifacts/reports/injection_oracle.md"
    if path.exists():
        return read_report_status(path) == "PASS"
    hyps = root / "specs/hypotheses.yaml"
    if not hyps.exists():
        return False
    reg = yaml.safe_load(hyps.read_text()) or {}
    status = (reg.get("hypotheses") or {}).get("H0", {}).get("status")
    return str(status).strip().upper() == "PASS"


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def persist_ridge_checks(root: Path, payload: dict[str, Any]) -> Path:
    dest = root / "artifacts/manifests/ridge_checks.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(_jsonable(payload), indent=2) + "\n")
    return dest


def gpu_timings(*, device: str = "cuda") -> dict[str, Any]:
    """Micro-evals. Uses CUDA when present."""
    dev = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
    out: dict[str, Any] = {"device": str(dev)}

    n, d = (128_000, 8192) if dev.type == "cuda" else (2048, 256)
    x = torch.randn(n, d, device=dev, dtype=torch.float64)
    y = torch.randn(n, 128, device=dev, dtype=torch.float64)
    stats = RidgeStats.empty(d, 128)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    stats.add_torch(x, y)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    acc_s = time.perf_counter() - t0
    out["gram_accumulate_s"] = acc_s
    out["gram_accumulate_pass"] = bool(acc_s < 30.0)
    del x, y

    d_solve = 8192 if dev.type == "cuda" else 256
    s2 = RidgeStats.empty(d_solve, 128)
    rng = np.random.default_rng(0)
    s2.add(rng.standard_normal((d_solve + 64, d_solve)), rng.standard_normal((d_solve + 64, 128)))
    t0 = time.perf_counter()
    sol = solve_ridge(s2, 0.01, center=True)
    solve_s = time.perf_counter() - t0
    out["ridge_solve_s"] = solve_s
    out["ridge_solve_pass"] = bool(solve_s < 2.0 and np.isfinite(sol.weight).all())
    out["ridge_solve_cond"] = sol.cond
    out["ridge_solve_used_svd"] = sol.used_svd

    v, t = (32_768, 1024) if dev.type == "cuda" else (512, 64)
    ref = torch.randn(t, v, device=dev)
    cand = ref + 0.01 * torch.randn(t, v, device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    dist_metrics(ref, cand)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    kl_s = time.perf_counter() - t0
    out["dist_metrics_s"] = kl_s
    out["dist_metrics_pass"] = bool(kl_s < 0.050 or dev.type != "cuda")

    n_heads, t_tok, d_in, d_out = 8, (1024 if dev.type == "cuda" else 32), 1024, 128
    bundle = MapperBundle(k=1)
    w = np.eye(d_in, d_out, dtype=np.float32)
    b = np.zeros(d_out, dtype=np.float32)
    for h in range(n_heads):
        bundle.add(0, h, "K", w, b)
        bundle.add(0, h, "V", w, b)
    x_map = torch.randn(t_tok, d_in, device=dev, dtype=torch.bfloat16)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _layer in range(32 if dev.type == "cuda" else 2):
        apply_layer(x_map, bundle, 0, n_heads=n_heads)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    apply_s = time.perf_counter() - t0
    out["mapper_apply_s"] = apply_s
    out["mapper_apply_pass"] = bool(apply_s < 0.030 or dev.type != "cuda")
    return out


def prefix_ppl_protocol(numerics: dict[str, Any]) -> dict[str, Any]:
    """CPU analogue of the prefix-PPL protocol (full 2048-token WikiText lives on the GPU path)."""
    from kvport.metrics.ppl import (
        native_equals_full_forward_rel,
        next_token_nll,
        prefix_ppl,
        prefix_suffix_nll,
    )

    t, v, prefix = 16, 8, 8
    ids = torch.arange(t) % v
    logits = torch.zeros(t, v)
    logits[torch.arange(t - 1), ids[1:]] = 10.0
    nll_full = next_token_nll(logits, ids)
    ppl_full = prefix_ppl(nll_full[prefix - 1 :])
    ppl_pref = prefix_ppl(prefix_suffix_nll(logits, ids, prefix_len=prefix))
    rel = native_equals_full_forward_rel(ppl_pref, ppl_full)
    limit = float(numerics["fp32"]["prefix_ppl_rel"])
    return {
        "rel": rel,
        "limit": limit,
        "pass": bool(rel <= limit),
        "live": False,
        "note": "toy analogue; WikiText-2 1024/2048 needs a passing injection oracle and weights",
    }


def hellaswag_protocol(numerics: dict[str, Any]) -> dict[str, Any]:
    from kvport.evaluation.hellaswag import native_matches_lm_eval

    limit = float(numerics["hellaswag_native_pp"])
    lm_eval_available = False
    try:
        import lm_eval  # noqa: F401

        lm_eval_available = True
    except ImportError:
        lm_eval_available = False
    return {
        "limit_pp": limit,
        "live": False,
        "lm_eval_available": lm_eval_available,
        "n_200": None,
        "n_1000": None,
        "native_acc_norm": None,
        "lm_eval_acc_norm": None,
        "pass": None,
        "comparator": native_matches_lm_eval.__name__,
        "note": "native HellaSwag needs a passing injection oracle and 8B weights",
    }


def cell_parquet(out_dir: Path) -> dict[str, Any]:
    from kvport.evaluation.runner import evaluate_cell, write_rows

    native = torch.zeros(8, 6)
    native[:, 0] = 5.0
    cand = native.clone()
    floor = torch.zeros(8, 6)
    floor[:, 1] = 5.0
    rows = evaluate_cell(
        cell_id="cpu_fixture",
        split="dev",
        logits_native=native,
        logits_by_condition={"floor": floor, "ceiling": native, "candidate": cand},
        ll_by_condition={
            "floor": np.full(8, -10.0),
            "ceiling": np.full(8, -2.0),
            "candidate": np.full(8, -2.1),
        },
        mapper_sha="cpu-fixture",
        split_hash="cpu-fixture",
        manifest="cpu_fixture",
    )
    path = Path(out_dir) / "metrics" / "cpu_fixture_cell.parquet"
    t0 = time.perf_counter()
    write_rows(path, rows)
    elapsed = time.perf_counter() - t0
    return {
        "path": str(path),
        "n_rows": len(rows),
        "elapsed_s": elapsed,
        "budget_min": 6.0,
        "pass": bool(elapsed / 60.0 < 6.0),
        "live": False,
    }


def load_wikitext_texts(n: int = 100, *, min_chars: int = 400) -> list[str]:
    from datasets import load_dataset

    from kvport.config import ROOT

    cfg = yaml.safe_load((ROOT / "configs/data/wikitext2.yaml").read_text())
    ds = load_dataset(
        cfg["repo_id"],
        cfg["subset"],
        split="validation",
        revision=str(cfg["revision"]),
    )
    texts: list[str] = []
    for row in ds:
        text = str(row.get("text") or "").strip()
        if len(text) < min_chars:
            continue
        texts.append(text)
        if len(texts) >= n:
            break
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


def run_live_same_model(
    name: str,
    *,
    device: str,
    numerics: dict[str, Any],
    out_dir: Path,
    n_docs: int = 100,
    seq_len: int = 1024,
) -> dict[str, Any]:
    """Qwen→Qwen / Llama→Llama capture + same-model control."""
    from kvport.config import load_model_config
    from kvport.data.capture import extract
    from kvport.evaluation.same_model import run_same_model_control, squeeze_kv
    from kvport.model_io.base import load_hf

    cfg = load_model_config(name)
    adapter = load_hf(cfg, device=device, torch_dtype=torch.bfloat16, assert_warm_s=90.0)
    texts = load_wikitext_texts(n_docs)
    ks = []
    vs = []
    qs = []
    for text in texts:
        grid = adapter.tokenize(text)
        if grid.length < seq_len:
            continue
        grid = _crop_grid(grid, seq_len)
        q_pos = torch.arange(min(64, seq_len), device=grid.token_ids.device)
        cache = extract(adapter, grid, q_positions=q_pos)
        k, v = squeeze_kv(cache.kv)
        ks.append(k.float().cpu())
        vs.append(v.float().cpu())
        if cache.sampled_q is not None:
            qs.append(cache.sampled_q.float().cpu())
        if len(ks) >= n_docs:
            break
    if not ks:
        return {"name": name, "error": "no eligible WikiText docs at seq_len"}
    k = torch.cat(ks, dim=2)
    v = torch.cat(vs, dim=2)
    q = torch.cat(qs, dim=2) if qs else None
    reports = Path(out_dir) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    row = run_same_model_control(
        numerics=numerics,
        k=k,
        v=v,
        sampled_q=q,
        adapter=adapter,
        texts=texts[:8],
        out_dir=reports,
        name=name,
    )
    row["n_docs"] = len(ks)
    row["seq_len"] = seq_len
    row["repo_id"] = cfg.repo_id
    row["revision"] = cfg.revision
    row["live"] = True
    return row


def run_live_prefix_ppl(adapter: Any, *, seq_len: int = 2048, prefix: int = 1024) -> dict[str, Any]:
    from kvport.metrics.ppl import (
        native_equals_full_forward_rel,
        next_token_nll,
        prefix_ppl,
        prefix_suffix_nll,
    )

    texts = load_wikitext_texts(8, min_chars=2000)
    model = adapter.loaded.model
    rels: list[float] = []
    for text in texts:
        grid = adapter.tokenize(text)
        if grid.length < seq_len:
            continue
        ids = grid.token_ids[:, :seq_len].to(next(model.parameters()).device)
        with torch.no_grad():
            out = model(ids, use_cache=False)
        logits = out.logits[0].float()
        nll_full = next_token_nll(logits, ids[0])
        ppl_full = prefix_ppl(nll_full[prefix - 1 :])
        ppl_pref = prefix_ppl(prefix_suffix_nll(logits, ids[0], prefix_len=prefix))
        rels.append(native_equals_full_forward_rel(ppl_pref, ppl_full))
        del out
        break
    if not rels:
        return {"live": True, "pass": False, "error": "no 2048-token WikiText chunk"}
    rel = float(rels[0])
    return {
        "live": True,
        "rel": rel,
        "pass": bool(rel <= 1e-3),
        "prefix": prefix,
        "seq_len": seq_len,
    }


def run_live_hellaswag(adapter: Any, numerics: dict[str, Any], *, n: int = 200) -> dict[str, Any]:
    from kvport.evaluation.hellaswag import (
        acc_norm_with_gold,
        load_hellaswag_subset,
        native_matches_lm_eval,
        score_item,
    )

    items = load_hellaswag_subset(n)
    scored: list[tuple[list[float], int]] = []
    model = adapter.loaded.model
    device = next(model.parameters()).device
    for item in items:
        ending_ll: list[float] = []
        ending_len: list[int] = []
        for ending in item.endings:
            grid = adapter.tokenize(item.context + ending)
            ctx = adapter.tokenize(item.context)
            ids = grid.token_ids.to(device)
            with torch.no_grad():
                out = model(ids, use_cache=False)
            logits = out.logits[0].float()
            logp = torch.nn.functional.log_softmax(logits, dim=-1)
            start = max(int(ctx.length) - 1, 0)
            nll = 0.0
            length = 0
            for t in range(start, int(grid.length) - 1):
                nll += float(-logp[t, int(grid.token_ids[0, t + 1])])
                length += 1
            ending_ll.append(-nll)
            ending_len.append(max(length, 1))
            del out
        scored.append(score_item(ending_ll, ending_len, item.gold))
    native_acc = acc_norm_with_gold(scored)
    lm_acc = None
    try:
        from lm_eval import simple_evaluate

        cfg = adapter.loaded.cfg
        results = simple_evaluate(
            model="hf",
            model_args=f"pretrained={cfg.repo_id},revision={cfg.revision},dtype=bfloat16",
            tasks=["hellaswag"],
            limit=n,
            device=str(device),
        )
        hs = results["results"]["hellaswag"]
        lm_acc = float(hs.get("acc_norm,none") or hs.get("acc_norm"))
    except Exception as exc:  # noqa: BLE001 — record, do not invent a match
        lm_acc = None
        lm_err = str(exc)
    else:
        lm_err = None
    matched = None
    if lm_acc is not None:
        matched = native_matches_lm_eval(
            native_acc, lm_acc, limit_pp=numerics["hellaswag_native_pp"]
        )
    return {
        "live": True,
        "n": n,
        "native_acc_norm": native_acc,
        "lm_eval_acc_norm": lm_acc,
        "lm_eval_error": lm_err,
        "pass": matched,
        "limit_pp": numerics["hellaswag_native_pp"],
    }


def run_ridge_gpu_checks(
    *,
    device: str = "cuda",
    live_8b: bool | None = None,
    persist_root: Path | None = None,
) -> dict[str, Any]:
    """Same-model and harness checks. The caller has already verified the injection oracle."""
    from kvport.config import ROOT, load_model_config
    from kvport.determinism import set_determinism
    from kvport.evaluation.same_model import run_same_model_control
    from kvport.model_io.base import ToyAdapter

    set_determinism(0)
    numerics = yaml.safe_load((ROOT / "specs/numerics.yaml").read_text())
    live = live_8b if live_8b is not None else (torch.cuda.is_available() and device == "cuda")
    out_dir = persist_root or ROOT / "artifacts"
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "timings": gpu_timings(device=device if live else "cpu"),
        "live_8b": live,
        "same_model": {},
        "prefix_ppl": prefix_ppl_protocol(numerics),
        "hellaswag": hellaswag_protocol(numerics),
        "cell_parquet": cell_parquet(out_dir),
    }
    if live:
        for name in ("qwen3_8b_base", "llama31_8b"):
            payload["same_model"][name] = run_live_same_model(
                name, device=device, numerics=numerics, out_dir=out_dir
            )
        from kvport.model_io.base import load_hf

        cfg = load_model_config("qwen3_8b_base")
        adapter = load_hf(cfg, device=device, torch_dtype=torch.bfloat16, assert_warm_s=90.0)
        payload["prefix_ppl"] = run_live_prefix_ppl(adapter)
        payload["hellaswag"] = run_live_hellaswag(adapter, numerics, n=200)
        payload["hellaswag_1000"] = run_live_hellaswag(adapter, numerics, n=1000)
    else:
        toy = ToyAdapter()
        for name in ("qwen3_8b_base", "llama31_8b"):
            cfg = load_model_config(name)
            row = run_same_model_control(
                numerics=numerics,
                adapter=toy,
                out_dir=reports,
                name=f"{name}_cpu_fixture",
            )
            row["repo_id"] = cfg.repo_id
            row["revision"] = cfg.revision
            row["live"] = False
            row["note"] = (
                "CPU fixture; identity tokenizer + endpoint. "
                "8B capture requires a passing injection oracle."
            )
            payload["same_model"][name] = row
    return payload


def run_ridge_checks(*, root: Path | None = None, device: str = "cuda") -> dict[str, Any]:
    from kvport.config import ROOT

    root = root or ROOT
    if not injection_oracle_passed(root):
        body = {
            "blocked": True,
            "reason": "injection oracle not PASS; mapper GPU jobs are forbidden",
            "wave": "ridge_checks",
            "function": "ridge_stats",
            "live_8b": False,
        }
        persist_ridge_checks(root, body)
        return body
    body = run_ridge_gpu_checks(device=device, persist_root=root / "artifacts")
    body["blocked"] = False
    body["wave"] = "ridge_checks"
    body["function"] = "ridge_stats"
    persist_ridge_checks(root, body)
    return body
