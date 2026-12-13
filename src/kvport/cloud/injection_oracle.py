"""injection-oracle body (imported from Modal and CPU tests)."""

from __future__ import annotations

import hashlib
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor


def oracle_prompts(n: int) -> list[str]:
    base = [
        "The history of mathematics is a history of invented notation.",
        "def fib(n):\n    return n if n < 2 else fib(n-1)+fib(n-2)",
        "Café naïve vis-à-vis the 42nd Street station.",
        "In 2024 the committee published a 128-page addendum.",
        "Whitespace\n\tand punctuation: {a: 1, b: 2}.",
    ]
    return [f"{base[i % len(base)]} prompt-{i:04d}" for i in range(n)]


def _row(result: Any) -> dict[str, Any]:
    row = {
        "n": result.n,
        "mean_kl": result.mean_kl,
        "top1_acc": result.top1_acc,
        "greedy_acc": result.greedy_acc,
        "max_abs_dlogit": result.max_abs_dlogit,
        "dtype": result.dtype,
    }
    kl = getattr(result, "per_prompt_kl", None)
    if kl:
        row["per_prompt_kl"] = list(kl)
    return row


def _empty_cuda() -> None:
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _exc(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:400]


def _tensor_sha256(t: Tensor) -> str:
    blob = t.detach().cpu().contiguous()
    return hashlib.sha256(blob.view(torch.uint8).numpy().tobytes()).hexdigest()


def _wikitext_chunks(root: Path) -> list[str]:
    path = root / "tests/golden/wikitext/sample.txt"
    if not path.exists():
        return []
    text = path.read_text()
    return [chunk.strip() for chunk in text.split("\n") if chunk.strip()]


def _drift_slope(adapter: Any, cfg: Any, device: str) -> dict[str, Any]:
    import numpy as np

    from kvport.rope.base import apply_rotary, strip_rotary

    positions = (0, 1023, 4095, 8191, 16383)
    dim = cfg.expected_head_dim
    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    errs: list[float] = []
    for t in positions:
        pos = torch.tensor([t], device=device)
        cos, sin = adapter.rotary_cos_sin(pos)
        key = torch.randn(1, dim, generator=gen, device=device)
        rec = strip_rotary(apply_rotary(key, cos, sin), cos, sin)
        errs.append(float((rec - key).abs().max()))
    slope = float(np.polyfit(positions, errs, 1)[0])
    return {"positions": list(positions), "errs": errs, "slope": slope, "max_err": max(errs)}


def _compose_llama_qwen(
    rotary: dict[str, tuple[Tensor, Tensor]], numerics: dict[str, Any]
) -> dict[str, Any]:
    from kvport.rope.base import apply_rotary, compose
    from kvport.transport.endpoint import EndpointTransport

    if "llama31_8b" not in rotary or "qwen3_8b_base" not in rotary:
        return {"skipped": "need cos/sin from both models"}
    t_s, dim, heads = 2048, 128, 2
    device = torch.device("cpu")
    cos_s, sin_s = rotary["llama31_8b"]
    cos_t, sin_t = rotary["qwen3_8b_base"]
    spans = torch.stack([torch.arange(t_s), torch.arange(t_s) + 1], dim=-1)
    keys = torch.randn(1, heads, t_s, dim, device=device)
    keys_rot = apply_rotary(keys, cos_s.to(device), sin_s.to(device))
    op = EndpointTransport().build(spans, spans)
    out = compose(
        keys_rot,
        op,
        cos_s.to(device),
        sin_s.to(device),
        cos_t.to(device),
        sin_t.to(device),
        role="K",
    )
    ratio = out.norm(dim=-1) / keys.norm(dim=-1).clamp_min(1e-8)
    p99 = float(torch.quantile(ratio.reshape(-1), 0.99))
    return {
        "p99": p99,
        "finite": bool(torch.isfinite(out).all()),
        "pass": bool(torch.isfinite(out).all() and 0.1 <= p99 <= 10.0),
        "rope_roundtrip_limit": numerics["fp32"]["rope_roundtrip_max_rel"],
    }


def _stage_extras(
    adapter: Any, cfg: Any, text: str, numerics: dict[str, Any], root: Path
) -> dict[str, Any]:
    from kvport.data.eligibility import DEFAULT_MIN_CONTENT_TOKENS
    from kvport.inject.bos import save_bos_fixture
    from kvport.inject.decode import generate
    from kvport.model_io.base import Q_HOOK_MAX_M, PaddingError
    from kvport.rope.roundtrip import roundtrip_stats

    extras: dict[str, Any] = {
        "eligibility_default_min_content_tokens": DEFAULT_MIN_CONTENT_TOKENS,
    }
    grid = adapter.tokenize(text)
    q_pos = torch.arange(min(8, grid.length)) if grid.length else None
    cache = adapter.capture(grid, q_positions=q_pos)
    extras["capture_point"] = cache.capture_point
    extras["adds_bos"] = bool(grid.special_mask[0, 0].item()) if grid.length else False
    extras["kv_dtype"] = str(cache.kv.dtype).replace("torch.", "")
    extras["kv_shape"] = list(cache.kv.shape)
    extras["kv_layout"] = "BHTD"
    extras["q_hook_m_max"] = Q_HOOK_MAX_M
    if cache.sampled_q is None:
        extras["q_hook"] = "missing"
    else:
        extras["q_hook_shape"] = list(cache.sampled_q.shape)
        extras["q_hook_ok"] = (
            cache.sampled_q.ndim == 4
            and cache.sampled_q.shape[0] == cfg.expected_layers
            and cache.sampled_q.shape[1] == cfg.expected_query_heads
            and cache.sampled_q.shape[-1] == cfg.expected_head_dim
            and cache.sampled_q.shape[-2] <= Q_HOOK_MAX_M
        )

    pos = grid.position_ids[0]
    cos, sin = adapter.rotary_cos_sin(pos)
    extras["extracted_key_roundtrip"] = roundtrip_stats(
        cache.kv[0, 0, 0].to(torch.float32), cos, sin
    )

    try:
        extras["drift_16383"] = _drift_slope(
            adapter, cfg, str(next(adapter.loaded.model.parameters()).device)
        )
    except Exception as exc:  # noqa: BLE001
        extras["drift_16383"] = {"error": _exc(exc)}

    try:
        device = next(adapter.loaded.model.parameters()).device
        pos2048 = torch.arange(2048, device=device)
        cos2048, sin2048 = adapter.rotary_cos_sin(pos2048)
        extras["_cos_sin_2048"] = (cos2048.detach().cpu(), sin2048.detach().cpu())
    except Exception as exc:  # noqa: BLE001
        extras["cos_sin_2048_error"] = _exc(exc)

    pad_id = getattr(adapter.loaded.tokenizer, "pad_token_id", None)
    extras["pad_token_id"] = pad_id
    if pad_id is None:
        extras["padding"] = "no_pad_token"
    else:
        padded_ids = torch.cat(
            [grid.token_ids, torch.full_like(grid.token_ids, int(pad_id))],
            dim=0,
        )
        padded = replace(
            grid,
            token_ids=padded_ids,
            byte_spans=grid.byte_spans.repeat(2, 1, 1),
            special_mask=grid.special_mask.repeat(2, 1),
            position_ids=grid.position_ids.repeat(2, 1),
        )
        try:
            adapter.capture(padded)
            extras["padding"] = "accepted_unexpected"
        except PaddingError:
            extras["padding"] = "PaddingError"

    try:
        grid8 = replace(
            grid,
            token_ids=grid.token_ids.repeat(8, 1),
            byte_spans=grid.byte_spans.repeat(8, 1, 1),
            special_mask=grid.special_mask.repeat(8, 1),
            position_ids=grid.position_ids.repeat(8, 1),
        )
        kv1 = adapter.capture(grid).kv.to(torch.float32)
        kv8 = adapter.capture(grid8).kv.to(torch.float32)
        denom = kv1.abs().max().clamp_min(1e-8)
        rels = [float((kv8[:, :, b] - kv1[:, :, 0]).abs().max() / denom) for b in range(8)]
        extras["batch8"] = {
            "max_rel": max(rels),
            "pass": max(rels) <= numerics["bf16"]["batch_equivalence"],
        }
    except PaddingError:
        extras["batch8"] = "PaddingError"
    except Exception as exc:  # noqa: BLE001
        extras["batch8"] = {"error": _exc(exc)}

    empty = adapter.tokenize("")
    extras["empty_len"] = empty.length
    extras["empty_special"] = bool(empty.special_mask.any()) if empty.length else False
    if cfg.adds_bos:
        bos = adapter.capture(empty) if empty.length else None
        if bos is not None:
            extras["bos_t"] = int(bos.kv.shape[-2])
            extras["bos_sha256"] = _tensor_sha256(bos.kv)
            extras["bos_revision"] = cfg.revision
            try:
                save_bos_fixture(
                    root / "tests/golden/bos/llama31_8b.pt", bos.kv, revision=cfg.revision
                )
                extras["bos_fixture_written"] = True
            except Exception as exc:  # noqa: BLE001
                extras["bos_fixture_written"] = _exc(exc)
    else:
        extras["qwen_no_bos"] = not extras["adds_bos"]
        if empty.length:
            adapter.capture(empty)

    one = adapter.tokenize("a")
    extras["one_token_len"] = one.length
    adapter.capture(one)

    chunks = _wikitext_chunks(root)
    wiki_rows = []
    for chunk in chunks[:6]:
        g = adapter.tokenize(chunk)
        captured = adapter.capture(g)
        wiki_rows.append({"n_tokens": g.length, "t_cache": int(captured.kv.shape[-2])})
    extras["wikitext_chunks"] = wiki_rows

    try:
        extras["crop_identity"] = _crop_identity(adapter, text)
    except Exception as exc:  # noqa: BLE001
        extras["crop_identity"] = {"error": _exc(exc)}
    try:
        extras["prefix_prefill_identity"] = _prefix_prefill_identity(adapter, text)
    except Exception as exc:  # noqa: BLE001
        extras["prefix_prefill_identity"] = {"error": _exc(exc)}
    try:
        extras["layer_hidden_drift"] = _layer_hidden_drift(adapter, text)
    except Exception as exc:  # noqa: BLE001
        extras["layer_hidden_drift"] = {"error": _exc(exc)}

    if grid.length >= 2:
        prefix = adapter.capture(
            replace(
                grid,
                token_ids=grid.token_ids[:, :-1],
                byte_spans=grid.byte_spans[:, :-1],
                special_mask=grid.special_mask[:, :-1],
                position_ids=grid.position_ids[:, :-1],
            )
        )
        tokens = generate(adapter, prefix, grid.token_ids[:, -1], max_new_tokens=32)
        extras["generate"] = {
            "n_tokens": len(tokens),
            "forward_count": int(adapter.forward_count),
            "prompt_length": grid.length,
            "no_prompt_prefill": int(adapter.forward_count) == 1 and grid.length != 32,
        }

    return extras


def _math_sdpa():
    """Force the math SDP kernel so SDPA is comparable to eager."""
    import contextlib

    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel(SDPBackend.MATH)
    except Exception:  # noqa: BLE001 — older torch
        return contextlib.nullcontext()


def _eager_sdpa_kl(cfg: Any, text: str, device: str, numerics: dict[str, Any]) -> dict[str, Any]:
    """Fp32 last-token KL(eager || math-SDPA) vs numerics.fp32.backend_parity_kl."""
    from kvport.metrics.distribution import dist_metrics
    from kvport.model_io.base import forward_last_logit, load_hf

    adapter_e = load_hf(cfg, device=device, torch_dtype=torch.float32, attn_implementation="eager")
    ids = adapter_e.tokenize(text).token_ids.to(device)
    with torch.no_grad():
        logits_e = forward_last_logit(adapter_e.loaded.model, ids).logits[0, -1:].float().cpu()
    del adapter_e
    _empty_cuda()
    adapter_s = load_hf(cfg, device=device, torch_dtype=torch.float32, attn_implementation="sdpa")
    with torch.no_grad(), _math_sdpa():
        logits_s = forward_last_logit(adapter_s.loaded.model, ids).logits[0, -1:].float().cpu()
    del adapter_s
    _empty_cuda()
    metrics = dist_metrics(logits_e, logits_s)
    limit = numerics["fp32"]["backend_parity_kl"]
    return {
        "mean_kl": metrics.mean_kl,
        "limit": limit,
        "dtype": "float32",
        "sdpa_kernel": "math",
        "pass": metrics.mean_kl <= limit,
    }


def run_backend_parity(*, device: str = "cuda") -> dict[str, Any]:
    """Live 8B check of batch-1 vs batch-8 and eager vs SDPA parity."""
    import yaml

    from kvport.config import ROOT, load_model_config
    from kvport.determinism import set_determinism
    from kvport.model_io.base import load_hf

    set_determinism(0)
    numerics = yaml.safe_load((ROOT / "specs/numerics.yaml").read_text())
    text = oracle_prompts(1)[0]
    out: dict[str, Any] = {"text": text}
    passed = True
    for name in ("qwen3_8b_base", "llama31_8b"):
        cfg = load_model_config(name)
        adapter = load_hf(cfg, device=device, torch_dtype=torch.bfloat16)
        grid = adapter.tokenize(text)
        grid8 = replace(
            grid,
            token_ids=grid.token_ids.repeat(8, 1),
            byte_spans=grid.byte_spans.repeat(8, 1, 1),
            special_mask=grid.special_mask.repeat(8, 1),
            position_ids=grid.position_ids.repeat(8, 1),
        )
        kv1 = adapter.capture(grid).kv.to(torch.float32)
        kv8 = adapter.capture(grid8).kv.to(torch.float32)
        denom = kv1.abs().max().clamp_min(1e-8)
        rels = [float((kv8[:, :, b] - kv1[:, :, 0]).abs().max() / denom) for b in range(8)]
        batch8 = {
            "max_rel": max(rels),
            "limit": numerics["bf16"]["batch_equivalence"],
            "pass": max(rels) <= numerics["bf16"]["batch_equivalence"],
        }
        del adapter
        _empty_cuda()
        eager_sdpa = _eager_sdpa_kl(cfg, text, device, numerics)
        row = {"batch8": batch8, "eager_sdpa": eager_sdpa}
        out[name] = row
        passed = passed and bool(batch8["pass"]) and bool(eager_sdpa["pass"])
    out["passed"] = passed
    return out


def _prefix_prefill_identity(adapter: Any, text: str) -> dict[str, Any]:
    """Prefill tokens[:-1] only, decode last token vs full-prefill last logits."""
    from kvport.metrics.distribution import dist_metrics
    from kvport.model_io.base import decode_step_kwargs, forward_last_logit, last_logit_kwargs

    model = adapter.loaded.model
    device = next(model.parameters()).device
    ids = adapter.tokenize(text).token_ids.to(device)
    if ids.shape[-1] < 2:
        return {"skipped": "short"}
    keep = last_logit_kwargs(model)
    with torch.no_grad():
        full = forward_last_logit(model, ids, use_cache=True)
        ref = full.logits[0, -1:].float()
        del full
        prefix = model(ids[:, :-1], use_cache=True)
        pkv = prefix.past_key_values
        past_len = int(ids.shape[-1] - 1)
        kwargs = decode_step_kwargs(past_len, device)
        kwargs.pop("attention_mask", None)
        step = model(
            ids[:, -1:],
            past_key_values=pkv,
            use_cache=True,
            **kwargs,
        )
        cand = step.logits[0, -1:].float()
    metrics = dist_metrics(ref.cpu(), cand.cpu())
    delta = (ref.cpu() - cand.cpu()).abs()
    return {
        "mean_kl": metrics.mean_kl,
        "max_abs_dlogit": float(delta.max()),
        "top1": metrics.top1_acc,
        "construction": "prefix_prefill",
        "last_logit_kwargs": keep,
    }


def run_native_identity_floor(n_prompts: int = 200, device: str = "cuda") -> dict[str, Any]:
    """Measurement floor of the oracle itself: pure HF prefill-vs-decode, no KVPort cache
    code, aggregated over the same synthetic prompts — KL, top-1 flip rate, margins."""
    from kvport.config import load_model_config
    from kvport.determinism import set_determinism
    from kvport.model_io.base import load_hf

    set_determinism(0)
    texts = oracle_prompts(n_prompts)
    out: dict[str, Any] = {"n_prompts": n_prompts, "construction": "native_prefix_prefill"}
    for name in ("qwen3_8b_base", "llama31_8b"):
        cfg = load_model_config(name)
        adapter = load_hf(cfg, device=device, torch_dtype=torch.bfloat16)
        kls: list[float] = []
        flips = 0
        margins: list[float] = []
        model = adapter.loaded.model
        for text in texts:
            row = _prefix_prefill_identity(adapter, text)
            if "mean_kl" not in row:
                continue
            kls.append(float(row["mean_kl"]))
            flips += int(row["top1"] < 1.0)
            ids = adapter.tokenize(text).token_ids.to(next(model.parameters()).device)
            with torch.no_grad():
                from kvport.model_io.base import forward_last_logit

                ref = forward_last_logit(model, ids, use_cache=True).logits[0, -1].float()
            top2 = torch.topk(ref, 2).values
            margins.append(float(top2[0] - top2[1]))
        out[name] = {
            "native_mean_kl": float(sum(kls) / max(len(kls), 1)),
            "native_top1_agreement": 1.0 - flips / max(len(kls), 1),
            "native_flips": flips,
            "n": len(kls),
            "ref_top2_margin_p10": float(np.percentile(margins, 10)),
            "ref_top2_margin_median": float(np.percentile(margins, 50)),
        }
        del adapter
        _empty_cuda()
    return out


def _crop_identity(adapter: Any, text: str) -> dict[str, Any]:
    """Prefill, crop last KV row, decode last token — no BHTD round-trip."""
    from kvport.metrics.distribution import dist_metrics
    from kvport.model_io.base import decode_step_kwargs, forward_last_logit, last_logit_kwargs

    model = adapter.loaded.model
    device = next(model.parameters()).device
    ids = adapter.tokenize(text).token_ids.to(device)
    if ids.shape[-1] < 2:
        return {"skipped": "short"}
    keep = last_logit_kwargs(model)
    with torch.no_grad():
        full = forward_last_logit(model, ids, use_cache=True)
        ref = full.logits[0, -1:].float()
        pkv = full.past_key_values
        if not hasattr(pkv, "crop"):
            return {"error": "cache has no crop()"}
        pkv.crop(-1)
        past_len = int(ids.shape[-1] - 1)
        kwargs = decode_step_kwargs(past_len, device)
        kwargs.pop("attention_mask", None)
        step = model(
            ids[:, -1:],
            past_key_values=pkv,
            use_cache=True,
            **kwargs,
        )
        cand = step.logits[0, -1:].float()
    delta = (ref.cpu() - cand.cpu()).abs()
    metrics = dist_metrics(ref.cpu(), cand.cpu())
    return {
        "mean_kl": metrics.mean_kl,
        "max_abs_dlogit": float(delta.max()),
        "top1": metrics.top1_acc,
        "last_logit_kwargs": keep,
    }


def _layer_hidden_drift(adapter: Any, text: str) -> dict[str, Any]:
    """Per-layer last-token hidden-state drift (fp32): full prefill vs cached decode."""
    from kvport.model_io.base import decode_step_kwargs, forward_last_logit, last_logit_kwargs

    model = adapter.loaded.model
    device = next(model.parameters()).device
    ids = adapter.tokenize(text).token_ids.to(device)
    if ids.shape[-1] < 2:
        return {"skipped": "short"}
    last_logit_kwargs(model)
    with torch.no_grad():
        full = forward_last_logit(model, ids, use_cache=True, output_hidden_states=True)
        ref_h = [h[0, -1].float().cpu() for h in full.hidden_states]
        del full
        prefix = model(ids[:, :-1], use_cache=True)
        past_len = int(ids.shape[-1] - 1)
        kwargs = decode_step_kwargs(past_len, device)
        kwargs.pop("attention_mask", None)
        step = model(
            ids[:, -1:],
            past_key_values=prefix.past_key_values,
            use_cache=True,
            output_hidden_states=True,
            **kwargs,
        )
        cand_h = [h[0, -1].float().cpu() for h in step.hidden_states]
    rows = []
    peak_layer, peak = 0, 0.0
    for i, (a, b) in enumerate(zip(ref_h, cand_h, strict=False)):
        err = float((a - b).abs().max())
        rows.append({"layer": i, "max_abs": err})
        if err >= peak:
            peak, peak_layer = err, i
    return {"layers": rows, "peak_layer": peak_layer, "peak_max_abs": peak}


def run_injection_oracle(*, n_prompts: int = 1000, device: str = "cuda") -> dict[str, Any]:
    import yaml

    from kvport.config import ROOT, load_model_config
    from kvport.determinism import set_determinism
    from kvport.evaluation.oracle_report import render_oracle_report
    from kvport.evaluation.self_cache import oracle_passes, run_self_cache_oracle
    from kvport.model_io.base import load_hf
    from kvport.rope.roundtrip import roundtrip_stats

    set_determinism(0)
    numerics = yaml.safe_load((ROOT / "specs/numerics.yaml").read_text())
    texts = oracle_prompts(n_prompts)
    results: dict[str, Any] = {}
    rope_rows: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    extras: dict[str, Any] = {}
    rotary_2048: dict[str, tuple[Tensor, Tensor]] = {}
    passed = True
    for name in ("qwen3_8b_base", "llama31_8b"):
        cfg = load_model_config(name)
        try:
            t0 = time.perf_counter()
            adapter = load_hf(cfg, device=device, torch_dtype=torch.bfloat16, assert_warm_s=90.0)
            warm_s = time.perf_counter() - t0
        except Exception as exc:  # noqa: BLE001
            skipped[name] = f"bf16 load: {exc}"[:400]
            passed = False
            continue
        try:
            bf16 = run_self_cache_oracle(adapter, texts, logits_dtype=torch.bfloat16)
            grid = adapter.tokenize(texts[0])
            cache = adapter.capture(grid)
            k = cache.kv[0, 0, 0].to(torch.float32)
            pos = grid.position_ids[0]
            cos, sin = adapter.rotary_cos_sin(pos)
            rope_rows[name] = roundtrip_stats(k, cos, sin)
            extras[name] = _stage_extras(adapter, cfg, texts[0], numerics, ROOT)
            extras[name]["warm_load_s"] = warm_s
            extras[name]["per_prompt_kl_bf16"] = list(getattr(bf16, "per_prompt_kl", ()))
            extras[name]["last_logit_kwargs"] = True
            cos_sin = extras[name].pop("_cos_sin_2048", None)
            if cos_sin is not None:
                rotary_2048[name] = cos_sin
        except Exception as exc:  # noqa: BLE001
            skipped[name] = f"bf16 oracle: {exc}"[:400]
            passed = False
            del adapter
            _empty_cuda()
            continue
        del adapter
        _empty_cuda()
        try:
            extras[name]["eager_sdpa"] = _eager_sdpa_kl(cfg, texts[0], device, numerics)
        except Exception as exc:  # noqa: BLE001
            extras[name]["eager_sdpa"] = {"error": _exc(exc)}
        try:
            adapter_fp = load_hf(cfg, device=device, torch_dtype=torch.float32)
            fp32 = run_self_cache_oracle(adapter_fp, texts, logits_dtype=torch.float32)
            del adapter_fp
            _empty_cuda()
        except Exception as exc:  # noqa: BLE001
            skipped[name] = f"fp32 load/oracle: {exc}"[:400]
            passed = False
            continue
        results[name] = {"fp32": fp32, "bf16": bf16}
        passed = passed and oracle_passes(fp32, numerics, kind="fp32")
        passed = passed and oracle_passes(bf16, numerics, kind="bf16")
    extras["compose_2048"] = _compose_llama_qwen(rotary_2048, numerics)
    oracle_ok = passed and set(results) >= {"qwen3_8b_base", "llama31_8b"}
    report = render_oracle_report(
        results=results,
        passed=oracle_ok,
        note=(
            f"injection-oracle n={n_prompts}. Path B prefix-length prefill; "
            "logits_to_keep=1 reference; bf16 reduced-precision reduction off."
        ),
    )
    return {
        "passed": oracle_ok,
        "n": n_prompts,
        "rope": rope_rows,
        "skipped": skipped,
        "extras": extras,
        "oracle_report": report,
        "summary": {
            name: {k: _row(v) for k, v in kinds.items()} for name, kinds in results.items()
        },
    }
