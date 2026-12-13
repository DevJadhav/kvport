"""Handoff evaluation with a source cache that covers the receiver prefix.

Two measurements:

* ``run_handoff_eval_shard`` — continuation quality with a *live* source cache. The source
  model prefills the same text and its cache is cut at the receiver prefix's byte
  boundary, so every receiver row has a source token that ends with it ("matched
  coverage"). The stored captures instead crop both grids to 1024 tokens, which
  leaves the last Qwen->Llama receiver rows without a source (see
  ``kvport.transport.coverage``); that geometry is kept as the ``kvport_trunc`` arm.
  Each arm is teacher-forced on the real document continuation and on the receiver's
  own native greedy continuation; ``native``, ``kvport`` and ``cold`` are also decoded
  free-running. Recovery is ``(L_arm - L_cold) / (L_native - L_cold)``.
* ``run_handoff_latency_shard`` — direct handoff latency at matched length. For each
  length we build a real source cache (untimed), then time strip -> transport ->
  map -> RoPE -> inject -> bootstrap, and a cold receiver prefill of the same
  ``past + 1`` tokens. Nothing is extrapolated.

Only the frozen ridge bundles from ``frozen_candidate.json`` are used. No refit.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

N_GEN = 256
EVAL_DOCS = 100
EVAL_PAST = 1022  # eval_past_len(1024, 1024): the one-token probe
SEQ_LEN_STORED = 1024  # capture crops every capture to this many tokens
# token windows after the bootstrap token; (0, 1) on real text is the one-token probe
WINDOWS = ((0, 1), (1, 16), (16, 32), (32, 64), (64, 128), (128, 256))
HORIZONS = (1, 16, 32, 64, 128, 256)
TEXT_HORIZONS = (16, 32, 64, 128, 256)
MARGIN_TAU = 1.0  # native top-1 minus top-2 logit below which a flip is a near-tie
TOKEN_ARMS = ("native", "kvport", "kvport_trunc", "selfcache", "cold")  # per-token NLL kept
DATASETS = ("fineweb_dev", "fineweb_dev_cut", "fineweb_test_cut", "wikitext2", "stress")
WIKITEXT_CHUNK_TOKENS = EVAL_PAST + 2 + N_GEN
STRESS_PER_SLICE = 20
STRESS_SCORED = 8

HELLASWAG_ITEMS = 1000

HANDOFF_PASTS = (511, 1023, 1535, 2047, 3071, 4095)  # cold prefill of past+1 tokens
HANDOFF_DOCS = 12
HANDOFF_WARMUP = 2
HANDOFF_SCORED = 16
DOC_JOIN = 5  # dev texts concatenated per handoff context (~5.1k tokens)


def _repo() -> Path:
    from kvport.config import ROOT

    return ROOT


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timed(fn: Any) -> tuple[Any, float]:
    _sync()
    t0 = time.perf_counter()
    out = fn()
    _sync()
    return out, (time.perf_counter() - t0) * 1e3


def _directions(shard_i: int, n_shards: int) -> list[tuple[str, tuple[str, str]]]:
    from kvport.cloud.cross_family import PAIR

    gated = [(d, mm) for d, mm in PAIR.items() if mm[0] != mm[1]]
    return [gated[i] for i in range(len(gated)) if i % n_shards == shard_i]


def _load_adapter(name: str, device: torch.device, *, attn: str | None = None) -> Any:
    from kvport.config import load_model_config
    from kvport.model_io.base import load_hf

    return load_hf(
        load_model_config(name),
        device="cuda" if device.type == "cuda" else "cpu",
        torch_dtype=torch.bfloat16,
        attn_implementation=attn,
    )


def _handoff_root() -> Path:
    from kvport.cloud.cross_family import features_root

    return features_root() / "w10"  # directory name on existing volumes


# --------------------------------------------------------------------------- #
# Pure helpers (CPU-tested)
# --------------------------------------------------------------------------- #


def _first_divergence(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return min(len(a), len(b))


def lcp_from_top1(top1: list[int], margin: list[float] | None = None, tau: float = 0.0) -> int:
    """Tokens matched before the first top-1 miss when teacher-forcing a reference.

    With ``margin`` (the reference model's own top-1 minus top-2 logit per position) a
    miss at a position whose margin is below ``tau`` is treated as a near-tie and skipped.
    """
    for i, hit in enumerate(top1):
        if not hit and (margin is None or margin[i] >= tau):
            return i
    return len(top1)


def window_means(x: Tensor, n: int | None = None) -> list[float | None]:
    """Mean of ``x`` over each of ``WINDOWS`` (clipped to ``n``); None where empty."""
    n = int(x.shape[0]) if n is None else min(int(n), int(x.shape[0]))
    return [float(x[a : min(b, n)].float().mean()) if a < n else None for a, b in WINDOWS]


def cumulative_from_windows(win: list[float | None], n: int, h: int) -> float | None:
    """Mean over the first ``h`` tokens rebuilt from window means; None if ``n < h``."""
    if n < h:
        return None
    tot = 0.0
    for (a, b), m in zip(WINDOWS, win, strict=True):
        if a >= h:
            break
        if m is None or b > h:
            return None
        tot += m * (b - a)
    return tot / h


def survival(lcps: np.ndarray, at: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)) -> dict:
    """Fraction of documents whose matched prefix is at least ``t`` tokens."""
    return {str(t): float((lcps >= t).mean()) for t in at} if lcps.size else {}


def build_arms(
    mapped: Tensor, native: Tensor, *, mapped_trunc: Tensor | None = None, bos_row: bool = False
) -> dict[str, Tensor]:
    """Content-space candidate caches ``[L, 2, B, H, T, D]`` (role 0 = K, 1 = V).

    ``k_only`` / ``v_only`` transplant one role and keep the receiver's own for the other,
    so with ``selfcache`` and ``kvport`` they form the 2x2 that attributes the loss.
    """
    arms = {"kvport": mapped, "selfcache": native}
    if mapped_trunc is not None:
        arms["kvport_trunc"] = mapped_trunc
    k_only = mapped.clone()
    k_only[:, 1] = native[:, 1]
    v_only = mapped.clone()
    v_only[:, 0] = native[:, 0]
    arms["k_only"], arms["v_only"] = k_only, v_only
    if bos_row:  # receiver BOS row has no source token; the map writes its bias there
        b = mapped.clone()
        b[..., 0, :] = native[..., 0, :]
        arms["bos_native"] = b
    return arms


# --------------------------------------------------------------------------- #
# Model-side helpers
# --------------------------------------------------------------------------- #


def _prefill_joint(adapter: Any, ids: Tensor) -> Tensor:
    """Native prefill of ``ids``; rotated joint KV ``[L, 2, 1, H, T, D]`` on the device."""
    from kvport.cache_contract.adapters import layer_pairs_to_joint
    from kvport.model_io.base import _layer_kv

    with torch.no_grad():
        out = adapter.loaded.model(ids.unsqueeze(0), use_cache=True)
    pairs = [
        _layer_kv(out.past_key_values, layer) for layer in range(adapter.loaded.cfg.expected_layers)
    ]
    kv = layer_pairs_to_joint([(k.detach(), v.detach()) for k, v in pairs])
    del out
    return kv


def _as_cache(kv: Tensor, grid: Any, *, rope_applied: bool) -> Any:
    from kvport.types import CanonicalCache

    return CanonicalCache(kv=kv, rope_applied=rope_applied, grid=grid, manifest_hash="")


def _rotate_k(kv: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Content-space joint KV -> rotated K (V untouched), FP32 math, storage dtype out."""
    from kvport.rope.base import apply_rope

    out = kv.clone()
    k = apply_rope(
        kv[:, 0].float(),
        kv.new_zeros(1),
        cos.reshape(-1, cos.shape[-1]),
        sin.reshape(-1, sin.shape[-1]),
        role="K",
    )
    out[:, 0] = k.to(kv.dtype)
    return out


def _pkv(kv_rot: Tensor, model: Any) -> Any:
    """Fresh HF cache over ``kv_rot``. The model only ever ``torch.cat``s onto it, so the
    joint tensor is never written and one tensor can back many scoring passes."""
    from kvport.cache_contract.adapters import to_past_key_values_for_model

    return to_past_key_values_for_model(_as_cache(kv_rot, None, rope_applied=True), model)


def _score(model: Any, step: Tensor, labels: Tensor, pkv: Any, past: int) -> dict[str, Tensor]:
    """Teacher-forced NLL, top-1 agreement, top-2 logit margin and the predicted token at
    each step, given ``step`` inputs."""
    from kvport.cloud.within_family import _cache_forward_kwargs
    from kvport.metrics.ppl import nll_from_logits

    dev = step.device
    n = int(step.shape[-1])
    with torch.no_grad():
        if pkv is None:
            out = model(step.unsqueeze(0), use_cache=False)
        else:
            kw = _cache_forward_kwargs(past, past + n, dev)
            out = model(step.unsqueeze(0), past_key_values=pkv, use_cache=True, **kw)
    logits = out.logits[0].float()
    nll = nll_from_logits(logits, labels).cpu()
    pred = logits.argmax(-1)
    top1 = (pred == labels).float().cpu()
    top2 = logits.topk(2, dim=-1).values
    margin = (top2[:, 0] - top2[:, 1]).cpu()
    del out
    return {"nll": nll, "top1": top1, "margin": margin, "pred": pred.cpu()}


def _greedy_decode(model: Any, pkv: Any, tok: Tensor, pos: int, n: int) -> Tensor:
    """Free-running greedy decode of ``n`` tokens; ``tok`` sits at position ``pos`` and
    ``pkv`` (consumed in place, or None for no prefix) holds positions ``< pos``."""
    from kvport.model_io.base import decode_step_kwargs

    dev = tok.device
    gen: list[Tensor] = []
    for t in range(n):
        kw = decode_step_kwargs(pos + t, dev)
        kw.pop("attention_mask", None)
        with torch.no_grad():
            o = model(tok.view(1, 1), past_key_values=pkv, use_cache=True, **kw)
        pkv = o.past_key_values
        tok = o.logits[0, -1].argmax().view(1)
        gen.append(tok)
    return torch.cat(gen)


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #


def _dev_texts(dev_docs: list[int]) -> dict[int, str]:
    """Re-stream FineWeb-Edu with the capture eligibility filter (same order) and return the
    untruncated text of each dev doc, so a real continuation beyond the 1024-token cut
    is available."""
    from datasets import load_dataset

    from kvport.cloud.capture import TGT, _hf_tokenizer
    from kvport.config import CONFIGS, load_model_config, load_yaml
    from kvport.data.cross_family import (
        load_cross_family_config,
        n_content_tokens,
        truncate_to_receiver_bytes,
    )
    from kvport.transport.utf8 import tokenize_with_hf

    data = load_yaml(CONFIGS / "data" / "fineweb_edu.yaml")
    tok = _hf_tokenizer(TGT)
    rev = load_model_config(TGT).tokenizer_revision
    max_content = load_cross_family_config().target_seq_len
    want = set(dev_docs)
    last = max(want)
    ds = load_dataset(
        data["repo_id"],
        name=data["subset"],
        split="train",
        revision=str(data["revision"]),
        streaming=True,
    )
    out: dict[int, str] = {}
    n = 0
    for raw in ds:
        text = str(raw.get("text") or "")
        if not text:
            continue
        cut = truncate_to_receiver_bytes(text, tok, max_content, rev)
        if n_content_tokens(tokenize_with_hf(tok, cut, rev)) < max_content:
            continue
        if n in want:
            out[n] = text[:40_000]  # ~10k tokens; far more than 1024 + N_GEN
        n += 1
        if n > last:
            break
    return out


def _wikitext_chunks(n_chunks: int, chunk_tokens: int = WIKITEXT_CHUNK_TOKENS) -> list[str]:
    """Non-overlapping WikiText-2 test chunks of ``chunk_tokens`` Llama content tokens,
    returned as text so each model tokenizes the identical bytes."""
    from datasets import load_dataset

    from kvport.cloud.capture import TGT, _hf_tokenizer
    from kvport.config import CONFIGS, load_yaml

    cfg = load_yaml(CONFIGS / "data" / "wikitext2.yaml")
    ds = load_dataset(cfg["repo_id"], cfg["subset"], split="test", revision=str(cfg["revision"]))
    text = "\n\n".join(str(r["text"]) for r in ds)
    enc = _hf_tokenizer(TGT)(text, return_offsets_mapping=True, add_special_tokens=False)
    offs = enc["offset_mapping"]
    out: list[str] = []
    for start in range(0, len(offs) - chunk_tokens + 1, chunk_tokens):
        if len(out) >= n_chunks:
            break
        out.append(text[offs[start][0] : offs[start + chunk_tokens - 1][1]])
    return out


def run_handoff_prepare(*, n_wikitext: int = 2 * EVAL_DOCS) -> dict[str, Any]:
    """CPU: freeze the handoff eval texts on the features volume (idempotent)."""
    import hashlib

    from kvport.cloud.capture import TGT, _hf_tokenizer, _load_texts
    from kvport.cloud.cross_family import _commit, _split_docs
    from kvport.config import load_model_config
    from kvport.data.cross_family import load_cross_family_config, truncate_to_receiver_bytes

    root = _handoff_root()
    root.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}

    dev_path = root / "dev_full_texts.jsonl"
    if not dev_path.exists():
        stored = {int(r["index"]): r for r in _load_texts() if r.get("split") == "dev"}
        texts = _dev_texts(_split_docs("dev"))
        tok = _hf_tokenizer(TGT)
        rev = load_model_config(TGT).tokenizer_revision
        max_content = load_cross_family_config().target_seq_len
        rows = []
        for i in sorted(texts):
            cut = truncate_to_receiver_bytes(texts[i], tok, max_content, rev)
            ok = hashlib.sha256(cut.encode()).hexdigest() == stored.get(i, {}).get("sha256")
            rows.append({"index": i, "text": texts[i], "prefix_sha_ok": ok})
        dev_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    rows = [json.loads(line) for line in dev_path.read_text().splitlines() if line.strip()]
    out["fineweb_dev"] = {
        "n": len(rows),
        "n_prefix_sha_ok": int(sum(bool(r["prefix_sha_ok"]) for r in rows)),
    }

    wiki_path = root / "wikitext2_chunks.jsonl"
    if not wiki_path.exists():
        chunks = _wikitext_chunks(n_wikitext)
        wiki_path.write_text(
            "\n".join(json.dumps({"index": i, "text": t}) for i, t in enumerate(chunks)) + "\n"
        )
    out["wikitext2"] = {"n": sum(1 for line in wiki_path.read_text().splitlines() if line.strip())}
    _commit()
    return out


def _dataset_rows(dataset: str) -> list[dict[str, Any]]:
    """Eval texts as ``{"index", "text"}`` (plus ``slice`` for the stress set)."""
    if dataset in ("fineweb_dev_cut", "fineweb_test_cut"):
        from kvport.cloud.capture import _load_texts

        split = "dev" if dataset == "fineweb_dev_cut" else "test"
        return [
            {"index": int(r["index"]), "text": r["text"]}
            for r in _load_texts()
            if r.get("split") == split
        ]
    if dataset in ("fineweb_dev", "wikitext2"):
        name = "dev_full_texts.jsonl" if dataset == "fineweb_dev" else "wikitext2_chunks.jsonl"
        path = _handoff_root() / name
        if not path.exists():
            raise RuntimeError(f"{path} missing; run handoff_prepare first")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return [r for r in rows if r.get("prefix_sha_ok", True)]
    if dataset == "stress":
        from kvport.data.cross_family import STRESS_SLICES, stress_prompt

        return [
            {"index": s * STRESS_PER_SLICE + i, "text": stress_prompt(sl, i), "slice": sl}
            for s, sl in enumerate(STRESS_SLICES)
            for i in range(STRESS_PER_SLICE)
        ]
    raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")


# --------------------------------------------------------------------------- #
# Continuation eval with a live, matched-coverage source cache
# --------------------------------------------------------------------------- #


def _eval_doc(
    *,
    row_in: dict[str, Any],
    src_ad: Any,
    tgt_ad: Any,
    cbundle: Any,
    past_max: int,
    n_gen: int,
    free_run: bool,
    adaptive_past: bool,
    dev: torch.device,
) -> dict[str, Any] | None:
    from kvport.cloud.within_family import _crop_grid, _strip_cache_k
    from kvport.data.gathers import operator_for_caches
    from kvport.mappers.compiled import fast_map_kv
    from kvport.transport.coverage import source_prefix_count, uncovered_tail
    from kvport.transport.gather import gather_kv

    text = row_in["text"]
    model = tgt_ad.loaded.model
    tokz = tgt_ad.loaded.tokenizer
    tgt_full = tgt_ad.tokenize(text)
    ids_full = tgt_full.token_ids.reshape(-1).to(dev)
    n_t = int(ids_full.shape[0])
    # short (stress) docs: shrink the prefix so n_gen real tokens follow the bootstrap token
    past = min(past_max, n_t - 1 - n_gen) if adaptive_past else past_max
    if past < 8 or n_t < past + 2:
        return None
    n_ref = min(n_gen, n_t - past - 1)

    tgt_grid = _crop_grid(tgt_full, past)
    spans_t = tgt_grid.byte_spans.reshape(-1, 2)
    cut = int(spans_t[spans_t[:, 0] >= 0][:, 1].max())  # byte end of the last cached row
    src_full = src_ad.tokenize(text)
    n_s = source_prefix_count(src_full.byte_spans, cut)
    src_grid = _crop_grid(src_full, n_s)

    native_rot = _prefill_joint(tgt_ad, ids_full[:past])
    src_rot = _prefill_joint(src_ad, src_grid.token_ids.reshape(-1).to(dev))
    native = _strip_cache_k(_as_cache(native_rot, tgt_grid, rope_applied=True), tgt_ad)
    src_c = _strip_cache_k(_as_cache(src_rot, src_grid, rope_applied=True), src_ad)
    del src_rot
    tmpl = torch.zeros_like(native)
    tgt_c = _as_cache(tmpl, tgt_grid, rope_applied=False)

    def mapped_for(n_src: int) -> tuple[Tensor, Any]:
        cache = _as_cache(src_c[..., :n_src, :], _crop_grid(src_grid, n_src), rope_applied=False)
        op = operator_for_caches(cache, tgt_c, "endpoint")
        gk, gv = gather_kv(cache.kv[:, 0], cache.kv[:, 1], op)
        return fast_map_kv(tmpl, gk, gv, cbundle), op

    mapped, op = mapped_for(n_s)
    n_trunc = min(n_s, SEQ_LEN_STORED)
    trunc = mapped_for(n_trunc)[0] if n_trunc < n_s else None
    tail = uncovered_tail(src_grid.byte_spans[:, :n_trunc], tgt_grid.byte_spans, past)
    lag = uncovered_tail(src_grid.byte_spans, tgt_grid.byte_spans, past)  # matched source
    arms_c = build_arms(
        mapped, native, mapped_trunc=trunc, bos_row=bool(tgt_grid.special_mask.reshape(-1)[0])
    )

    pos = torch.arange(past, device=dev)
    cos, sin = tgt_ad.rotary_cos_sin(pos)
    cand = {name: _rotate_k(kv, cos, sin) for name, kv in arms_c.items()}
    cand["native"] = native_rot
    # RoPE-correction ablations on the matched-coverage map
    cand["rope_none"] = mapped  # keys injected without any rotation
    idx = op.row_to_col().to(dev)
    pos_src = torch.where(idx >= 0, idx, pos)  # rotate at the source token's own index
    cand["rope_srcpos"] = _rotate_k(mapped, *tgt_ad.rotary_cos_sin(pos_src))
    cand["rope_srcfreq"] = _rotate_k(mapped, *src_ad.rotary_cos_sin(pos))  # source schedule
    del arms_c, native

    boot = ids_full[past : past + 1]
    gen = _greedy_decode(model, _pkv(native_rot, model), boot, past, n_gen)
    refs = {"greedy": (torch.cat([boot, gen[:-1]]), gen)}
    if n_ref > 0:
        refs["real"] = (ids_full[past : past + n_ref], ids_full[past + 1 : past + 1 + n_ref])

    row: dict[str, Any] = {
        "doc": int(row_in["index"]),
        "past": past,
        "n_gen": n_gen,
        "n_ref": n_ref,
        "n_source_tokens": n_s,
        "n_source_trunc": n_trunc,
        "uncovered_trunc": tail["n_uncovered"],
        "uncovered_matched": lag["n_uncovered"],
        "byte_gap_matched": lag["byte_gap"],
        "tf": {},
        "tok": {},
        "steps": {},  # per decode step: fed token, target token, each cache's prediction
    }
    if "slice" in row_in:
        row["slice"] = row_in["slice"]
    for ref_name, (step, labels) in refs.items():
        n = int(labels.shape[0])
        scores = {
            arm: _score(model, step, labels, _pkv(kv, model), past) for arm, kv in cand.items()
        }
        scores["cold"] = _score(model, step, labels, None, past)
        margin = [float(x) for x in scores["native"]["margin"]]
        tf: dict[str, Any] = {}
        for arm, s in scores.items():
            top1 = [int(x) for x in s["top1"]]
            tf[arm] = {"win_nll": window_means(s["nll"], n), "win_top1": window_means(s["top1"], n)}
            if ref_name == "greedy":
                tf[arm]["lcp"] = lcp_from_top1(top1)
                tf[arm]["lcp_margin"] = lcp_from_top1(top1, margin, MARGIN_TAU)
        row["tf"][ref_name] = tf
        row["tok"][ref_name] = {
            arm: [round(float(x), 4) for x in scores[arm]["nll"]]
            for arm in TOKEN_ARMS
            if arm in scores
        }
        if ref_name == "greedy":
            row["tok"]["margin_native"] = [round(m, 3) for m in margin]
        row["steps"][ref_name] = {
            "input_ids": [int(x) for x in step],
            "label_ids": [int(x) for x in labels],
            "pred_ids": {arm: [int(x) for x in s["pred"]] for arm, s in scores.items()},
        }

    if free_run:
        ids_free = {
            "native": gen,
            "kvport": _greedy_decode(model, _pkv(cand["kvport"], model), boot, past, n_gen),
            "cold": _greedy_decode(model, None, boot, 0, n_gen),
        }
        g_nat = [int(x) for x in gen]
        ref_ids = [int(x) for x in refs["real"][1]] if "real" in refs else []
        row["free"] = {
            "ids": {a: [int(x) for x in v] for a, v in ids_free.items()},
            "ref_ids": ref_ids,
            # the same steps as strings, one entry per generated token
            "tokens": {a: tokz.convert_ids_to_tokens(v.tolist()) for a, v in ids_free.items()},
            "ref_tokens": tokz.convert_ids_to_tokens(ref_ids),
            "first_div": {
                a: _first_divergence(g_nat, [int(x) for x in ids_free[a]])
                for a in ("kvport", "cold")
            },
        }
        texts: dict[str, dict[str, str]] = {a: {} for a in (*ids_free, "ref")}
        for h in TEXT_HORIZONS:
            if h > n_gen:
                continue
            for a, v in ids_free.items():
                texts[a][str(h)] = tokz.decode(v[:h])
            if len(ref_ids) >= h:
                texts["ref"][str(h)] = tokz.decode(ref_ids[:h])
        row["text"] = texts
        row["text_prefix_tail"] = tokz.decode(ids_full[max(0, past - 80) : past + 1])
    return row


def _read_ckpt(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {int(r["doc"]): r for r in rows}


def run_handoff_eval_shard(
    shard_i: int,
    n_shards: int = 2,
    dataset: str = "fineweb_dev",
    n_docs: int = EVAL_DOCS,
    n_gen: int = N_GEN,
    run_tag: str = "full",
    free_run: bool = True,
    deadline_s: float = 8100.0,
) -> dict[str, Any]:
    """One shard = the directions ``i % n_shards == shard_i``; both models are loaded
    once. Rows are appended to the volume as they finish, so a rerun with the same
    ``run_tag`` resumes instead of recomputing."""
    from kvport.cloud.cross_family import _commit, _reload
    from kvport.cloud.frozen_eval import features_root_path, verify_frozen_candidate
    from kvport.mappers.bundle import load_bundle
    from kvport.mappers.compiled import compile_bundle
    from kvport.provenance import default_manifest, validate_manifest

    t0 = time.perf_counter()
    validate_manifest(default_manifest(gpu_type="A100-80GB"))
    reg = verify_frozen_candidate()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _reload()
    rows_in = _dataset_rows(dataset)
    past_max = EVAL_PAST
    if dataset == "stress":
        n_gen, free_run = min(n_gen, STRESS_SCORED), False
    directions = _directions(shard_i, n_shards)
    models = sorted({m for _, mm in directions for m in mm})
    adapters = {m: _load_adapter(m, device) for m in models}
    out: dict[str, Any] = {
        "shard": shard_i,
        "dataset": dataset,
        "run_tag": run_tag,
        "n_gen": n_gen,
        "complete": True,
        "directions": {},
    }
    for direction, (src_m, tgt_m) in directions:
        src_ad, tgt_ad = adapters[src_m], adapters[tgt_m]
        dev = next(tgt_ad.loaded.model.parameters()).device
        bundle = load_bundle(features_root_path() / "bundles" / reg["bundles"][direction]["stem"])
        # FP32 map: numerically the offline eval path (cloud/cross_family.endpoint_mapped_kv)
        cbundle = compile_bundle(bundle, dev, dtype=torch.float32)
        del bundle
        ckpt = _handoff_root() / run_tag / f"{dataset}__{direction}.jsonl"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        done = _read_ckpt(ckpt)
        rows = [done[k] for k in sorted(done)][:n_docs]
        n_skipped = 0
        with ckpt.open("a") as fh:
            for r in rows_in:
                if len(rows) >= n_docs:
                    break
                if int(r["index"]) in done:
                    continue
                if time.perf_counter() - t0 > deadline_s:
                    out["complete"] = False
                    break
                row = _eval_doc(
                    row_in=r,
                    src_ad=src_ad,
                    tgt_ad=tgt_ad,
                    cbundle=cbundle,
                    past_max=past_max,
                    n_gen=n_gen,
                    free_run=free_run,
                    adaptive_past=dataset == "stress",
                    dev=dev,
                )
                if row is None:
                    n_skipped += 1
                    continue
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
                if len(rows) % 10 == 0:
                    fh.flush()
                    _commit()
                    print(
                        f"handoff-eval eval {dataset} {direction}: {len(rows)} docs "
                        f"({time.perf_counter() - t0:.0f}s)",
                        flush=True,
                    )
        _commit()
        print(
            f"handoff-eval eval {dataset} {direction}: {len(rows)} docs, {n_skipped} skipped",
            flush=True,
        )
        out["directions"][direction] = {
            "src": src_m,
            "tgt": tgt_m,
            "rows": rows,
            "n": len(rows),
            "n_skipped": n_skipped,
        }
        del cbundle
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out["elapsed_s"] = time.perf_counter() - t0
    return out


# --------------------------------------------------------------------------- #
# Finalize (local, CPU)
# --------------------------------------------------------------------------- #


def _recovery(l_arm: Any, l_cold: Any, l_nat: Any) -> Any:
    return (l_arm - l_cold) / (l_nat - l_cold)


def _ci(x: list[float]) -> list[float]:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def _arm_stats(
    arm: np.ndarray, cold: np.ndarray, nat: np.ndarray, rng: Any, n_boot: int = 2000
) -> dict[str, Any]:
    """Pooled (ratio-of-means) recovery with a document bootstrap, the per-document
    mean of ratios, and the paired NLL excess over native."""
    from kvport.metrics.stats import recovery as per_doc_recovery

    idx = rng.integers(0, len(arm), size=(n_boot, len(arm)))
    rec_b = _recovery(arm[idx].mean(1), cold[idx].mean(1), nat[idx].mean(1))
    d_b = (arm - nat)[idx].mean(1)
    # metrics.stats.recovery is written for log-likelihoods; NLLs give the same ratio
    doc = per_doc_recovery(arm, cold, nat)
    return {
        "n": int(len(arm)),
        "nll": float(arm.mean()),
        "recovery_pooled": float(_recovery(arm.mean(), cold.mean(), nat.mean())),
        "recovery_pooled_ci95": _ci(list(rec_b[np.isfinite(rec_b)])),
        "recovery_mean_of_ratios": doc["mean"],
        "recovery_median_of_ratios": float(np.nanmedian(doc["recovery"])) if doc["n"] else None,
        "dnll_vs_native": float((arm - nat).mean()),
        "dnll_vs_native_ci95": _ci(list(d_b)),
        "frac_docs_worse_than_cold": float((arm > cold).mean()),
    }


def _with_stored_arm(row: dict[str, Any]) -> dict[str, Any]:
    """Add ``kvport_stored``: what the capture stored-capture geometry yields on every doc —
    the truncated-source cache where the source was truncated, else the matched one."""
    tf = {
        ref: {**arms, "kvport_stored": arms.get("kvport_trunc", arms["kvport"])}
        for ref, arms in row["tf"].items()
    }
    return {**row, "tf": tf}


def _ref_stats(rows: list[dict[str, Any]], ref: str, rng: Any) -> dict[str, Any]:
    rows = [r for r in rows if ref in r["tf"]]
    if not rows:
        return {}
    arms = sorted({a for r in rows for a in r["tf"][ref]})
    n_key = "n_ref" if ref == "real" else "n_gen"

    def series(arm: str, getter: Any) -> tuple[np.ndarray, np.ndarray]:
        vals = [getter(r, arm) if arm in r["tf"][ref] else None for r in rows]
        keep = np.array([v is not None for v in vals])
        return np.array([v for v in vals if v is not None], dtype=float), keep

    def table(getter: Any) -> dict[str, Any]:
        cold, keep_c = series("cold", getter)
        nat, keep_n = series("native", getter)
        if not keep_c.any() or not np.array_equal(keep_c, keep_n):
            return {}
        out: dict[str, Any] = {"nll_native": float(nat.mean()), "nll_cold": float(cold.mean())}
        for arm in arms:
            if arm in ("cold", "native"):
                continue
            x, keep = series(arm, getter)
            both = keep & keep_c  # arms absent on some docs (bos_native, kvport_trunc)
            if not both.any():
                continue
            sel = both[keep_c]
            out[arm] = _arm_stats(x[both[keep]], cold[sel], nat[sel], rng)
        return out

    out: dict[str, Any] = {"n": len(rows), "by_window": {}, "by_horizon": {}}
    for w, (a, b) in enumerate(WINDOWS):
        t = table(lambda r, arm, w=w: r["tf"][ref][arm]["win_nll"][w])
        if t:
            out["by_window"][f"{a + 1}-{b}"] = t
    for h in HORIZONS:
        t = table(
            lambda r, arm, h=h: cumulative_from_windows(r["tf"][ref][arm]["win_nll"], r[n_key], h)
        )
        if t:
            out["by_horizon"][str(h)] = t
    return out


def _overlap_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Tokens matched with the native greedy continuation before the first divergence."""

    def summarize(x: list[int]) -> dict[str, Any]:
        a = np.array(x, dtype=float)
        return {
            "n": int(a.size),
            "mean": float(a.mean()),
            "median": float(np.median(a)),
            "p25": float(np.percentile(a, 25)),
            "p75": float(np.percentile(a, 75)),
            "survival": survival(a),
        }

    out: dict[str, Any] = {"teacher_forced": {}, "teacher_forced_margin": {}, "free_run": {}}
    with_g = [r for r in rows if "greedy" in r["tf"]]
    for arm in sorted({a for r in with_g for a in r["tf"]["greedy"]}):
        rs = [r["tf"]["greedy"][arm] for r in with_g if arm in r["tf"]["greedy"]]
        out["teacher_forced"][arm] = summarize([x["lcp"] for x in rs])
        out["teacher_forced_margin"][arm] = summarize([x["lcp_margin"] for x in rs])
    free = [r for r in rows if "free" in r]
    for arm in ("kvport", "cold"):
        if free:
            out["free_run"][arm] = summarize([r["free"]["first_div"][arm] for r in free])
            ids = [(r["free"]["ids"]["native"], r["free"]["ids"][arm]) for r in free]
            out["free_run"][arm]["match_at"] = {
                str(h): float(
                    np.mean([np.mean(np.array(a[:h]) == np.array(b[:h])) for a, b in ids])
                )
                for h in TEXT_HORIZONS
                if all(len(a) >= h for a, _ in ids)
            }
    return out


def run_handoff_eval_finalize(
    parts: list[dict[str, Any]], *, repo: Path | None = None, out_name: str | None = None
) -> dict[str, Any]:
    repo = repo or _repo()
    rng = np.random.default_rng(0)
    head = parts[0] if parts else {}
    summary: dict[str, Any] = {
        "dataset": head.get("dataset"),
        "run_tag": head.get("run_tag"),
        "n_gen": head.get("n_gen"),
        "windows": [f"{a + 1}-{b}" for a, b in WINDOWS],
        "margin_tau": MARGIN_TAU,
        "complete": all(p.get("complete", True) for p in parts),
        "elapsed_s": [p.get("elapsed_s") for p in parts],
        "directions": {},
    }
    for p in parts:
        for direction, blob in (p.get("directions") or {}).items():
            rows = [_with_stored_arm(r) for r in blob.get("rows") or []]
            if not rows:
                continue
            tails = np.array([r["uncovered_trunc"] for r in rows])
            lags = np.array([r.get("uncovered_matched", 0) for r in rows])
            summary["directions"][direction] = {
                "n": len(rows),
                "n_skipped": blob.get("n_skipped"),
                "past_median": float(np.median([r["past"] for r in rows])),
                "n_source_tokens_median": float(np.median([r["n_source_tokens"] for r in rows])),
                "trunc_geometry": {
                    "frac_docs_uncovered": float((tails > 0).mean()),
                    "median_uncovered_rows": float(np.median(tails)),
                    "mean_uncovered_rows": float(tails.mean()),
                },
                # matched source: rows after the last source token that ends inside the
                # prefix (a coarser source token straddling the cut cannot be used)
                "matched_geometry": {
                    "frac_docs_lagged": float((lags > 0).mean()),
                    "mean_lagged_rows": float(lags.mean()),
                    "max_lagged_rows": int(lags.max()),
                },
                "real": _ref_stats(rows, "real", rng),
                "greedy": _ref_stats(rows, "greedy", rng),
                "overlap": _overlap_stats(rows),
            }
    name = out_name or f"handoff_eval_{summary['dataset']}_{summary['run_tag']}"
    (repo / "artifacts/manifests" / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# --------------------------------------------------------------------------- #
# HellaSwag: a task-level check of the same handoff
# --------------------------------------------------------------------------- #


def _hs_clean(text: str) -> str:
    """lm-eval's HellaSwag preprocessing (WikiHow artifacts)."""
    import re

    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def _kvport_rot(
    *, src_ad: Any, tgt_ad: Any, cbundle: Any, text: str, tgt_grid: Any, dev: torch.device
) -> Tensor:
    """Rotated KVPort cache for the receiver rows of ``tgt_grid``, from a live source
    prefill of ``text`` cut at the receiver prefix's byte boundary (matched coverage)."""
    from kvport.cloud.within_family import _crop_grid, _strip_cache_k
    from kvport.data.gathers import operator_for_caches
    from kvport.mappers.compiled import fast_map_kv
    from kvport.transport.coverage import source_prefix_count
    from kvport.transport.gather import gather_kv

    past = int(tgt_grid.token_ids.shape[-1])
    spans_t = tgt_grid.byte_spans.reshape(-1, 2)
    cut = int(spans_t[spans_t[:, 0] >= 0][:, 1].max())
    src_full = src_ad.tokenize(text)
    src_grid = _crop_grid(src_full, source_prefix_count(src_full.byte_spans, cut))
    src_rot = _prefill_joint(src_ad, src_grid.token_ids.reshape(-1).to(dev))
    src_c = _as_cache(
        _strip_cache_k(_as_cache(src_rot, src_grid, rope_applied=True), src_ad),
        src_grid,
        rope_applied=False,
    )
    l_t = tgt_ad.loaded.cfg.expected_layers
    shape = (l_t, *src_c.kv.shape[1:4], past, src_c.kv.shape[-1])
    tmpl = torch.zeros(shape, dtype=src_c.kv.dtype, device=dev)
    op = operator_for_caches(src_c, _as_cache(tmpl, tgt_grid, rope_applied=False), "endpoint")
    gk, gv = gather_kv(src_c.kv[:, 0], src_c.kv[:, 1], op)
    mapped = fast_map_kv(tmpl, gk, gv, cbundle)
    return _rotate_k(mapped, *tgt_ad.rotary_cos_sin(torch.arange(past, device=dev)))


def run_handoff_hellaswag_shard(
    shard_i: int,
    n_shards: int = 2,
    n_items: int = HELLASWAG_ITEMS,
    run_tag: str = "full",
    deadline_s: float = 2400.0,
) -> dict[str, Any]:
    """HellaSwag validation items scored by the receiver from its own prefill of the
    context, from the KVPort cache of the context, and from no context. The cache holds
    the context minus its last token; the ending is scored as a continuation."""
    from datasets import load_dataset

    from kvport.cloud.frozen_eval import features_root_path, verify_frozen_candidate
    from kvport.cloud.within_family import _crop_grid
    from kvport.config import CONFIGS, load_yaml
    from kvport.mappers.bundle import load_bundle
    from kvport.mappers.compiled import compile_bundle
    from kvport.provenance import default_manifest, validate_manifest

    t0 = time.perf_counter()
    validate_manifest(default_manifest(gpu_type="A100-80GB"))
    reg = verify_frozen_candidate()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(CONFIGS / "data" / "hellaswag.yaml")
    ds = load_dataset(cfg["repo_id"], split="validation", revision=str(cfg["revision"]))
    directions = _directions(shard_i, n_shards)
    models = sorted({m for _, mm in directions for m in mm})
    adapters = {m: _load_adapter(m, device) for m in models}
    out: dict[str, Any] = {"shard": shard_i, "run_tag": run_tag, "complete": True, "directions": {}}
    for direction, (src_m, tgt_m) in directions:
        src_ad, tgt_ad = adapters[src_m], adapters[tgt_m]
        model = tgt_ad.loaded.model
        dev = next(model.parameters()).device
        bundle = load_bundle(features_root_path() / "bundles" / reg["bundles"][direction]["stem"])
        cbundle = compile_bundle(bundle, dev, dtype=torch.float32)
        del bundle
        rows: list[dict[str, Any]] = []
        n_skipped = 0
        for i, item in enumerate(ds):
            if len(rows) >= n_items:
                break
            if time.perf_counter() - t0 > deadline_s:
                out["complete"] = False
                break
            query = f"{item['activity_label']}: {item['ctx_a']} {item['ctx_b'].capitalize()}"
            ctx = _hs_clean(query)
            tgt_ctx = tgt_ad.tokenize(ctx)
            ctx_ids = tgt_ctx.token_ids.reshape(-1).to(dev)
            past = int(ctx_ids.shape[0]) - 1  # the last context token is the bootstrap
            fulls = [
                tgt_ad.tokenize(f"{ctx} {_hs_clean(e)}").token_ids.reshape(-1).to(dev)
                for e in item["endings"]
            ]
            # the ending must not re-tokenize the context
            if past < 8 or any(
                f.shape[0] <= past + 1 or not torch.equal(f[: past + 1], ctx_ids) for f in fulls
            ):
                n_skipped += 1
                continue
            tgt_grid = _crop_grid(tgt_ctx, past)
            caches = {
                "native": _prefill_joint(tgt_ad, ctx_ids[:past]),
                "kvport": _kvport_rot(
                    src_ad=src_ad,
                    tgt_ad=tgt_ad,
                    cbundle=cbundle,
                    text=ctx,
                    tgt_grid=tgt_grid,
                    dev=dev,
                ),
                "cold": None,
            }
            ll: dict[str, list[float]] = {a: [] for a in caches}
            for full in fulls:
                step, labels = full[past:-1], full[past + 1 :]
                for arm, kv in caches.items():
                    pkv = _pkv(kv, model) if kv is not None else None
                    ll[arm].append(-float(_score(model, step, labels, pkv, past)["nll"].sum()))
            rows.append(
                {
                    "index": i,
                    "gold": int(item["label"]),
                    "n_ctx": past + 1,
                    "lens": [int(f.shape[0]) - past - 1 for f in fulls],
                    "ll": ll,
                }
            )
            if len(rows) % 100 == 0:
                print(
                    f"handoff-eval hellaswag {direction}: {len(rows)} items "
                    f"({time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )
        out["directions"][direction] = {
            "src": src_m,
            "tgt": tgt_m,
            "rows": rows,
            "n": len(rows),
            "n_skipped": n_skipped,
        }
        del cbundle
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out["elapsed_s"] = time.perf_counter() - t0
    return out


def run_handoff_hellaswag_finalize(
    parts: list[dict[str, Any]],
    *,
    repo: Path | None = None,
    out_name: str = "handoff_hellaswag_full",
) -> dict[str, Any]:
    """acc_norm (length-normalised log-likelihood) per cache, with a paired bootstrap."""
    repo = repo or _repo()
    rng = np.random.default_rng(0)
    summary: dict[str, Any] = {
        "complete": all(p.get("complete", True) for p in parts),
        "elapsed_s": [p.get("elapsed_s") for p in parts],
        "directions": {},
    }
    for p in parts:
        for direction, blob in (p.get("directions") or {}).items():
            rows = blob.get("rows") or []
            if not rows:
                continue
            gold = np.array([r["gold"] for r in rows])
            lens = np.array([r["lens"] for r in rows], dtype=float)
            pred = {
                a: (np.array([r["ll"][a] for r in rows]) / lens).argmax(1) for a in rows[0]["ll"]
            }
            hit = {a: (v == gold).astype(float) for a, v in pred.items()}
            idx = rng.integers(0, len(rows), size=(5000, len(rows)))
            entry: dict[str, Any] = {
                "n": len(rows),
                "n_skipped": blob.get("n_skipped"),
                "n_ctx_median": float(np.median([r["n_ctx"] for r in rows])),
            }
            for a, h in hit.items():
                entry[f"acc_norm_{a}"] = float(h.mean())
                entry[f"acc_norm_{a}_ci95"] = _ci(list(h[idx].mean(1)))
            for a in ("kvport", "cold"):
                d = hit[a] - hit["native"]
                entry[f"delta_{a}_minus_native"] = float(d.mean())
                entry[f"delta_{a}_minus_native_ci95"] = _ci(list(d[idx].mean(1)))
                entry[f"agree_with_native_{a}"] = float((pred[a] == pred["native"]).mean())
            entry["retention_kvport"] = entry["acc_norm_kvport"] / entry["acc_norm_native"]
            gap = entry["acc_norm_native"] - entry["acc_norm_cold"]
            entry["recovery_kvport"] = (
                (entry["acc_norm_kvport"] - entry["acc_norm_cold"]) / gap if gap > 0 else None
            )
            summary["directions"][direction] = entry
    (repo / "artifacts/manifests" / f"{out_name}.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary


# --------------------------------------------------------------------------- #
# Direct handoff latency at matched length
# --------------------------------------------------------------------------- #


def _handoff_once(
    *, src_ad: Any, tgt_ad: Any, cbundle: Any, text: str, past: int, dev: torch.device
) -> dict[str, Any] | None:
    from kvport.cache_contract.adapters import to_past_key_values_for_model
    from kvport.cloud.cross_family import reapply_target_rope
    from kvport.cloud.within_family import _crop_grid, _strip_cache_k
    from kvport.data.gathers import operator_for_caches
    from kvport.mappers.compiled import fast_map_kv
    from kvport.model_io.base import decode_step_kwargs, forward_last_logit
    from kvport.transport.coverage import source_prefix_count
    from kvport.transport.gather import gather_kv

    tgt_full = tgt_ad.tokenize(text)
    ids_full = tgt_full.token_ids.reshape(-1).to(dev)
    if int(ids_full.shape[0]) < past + 1 + HANDOFF_SCORED:
        return None
    tgt_grid = _crop_grid(tgt_full, past + 1)
    cut = int(tgt_grid.byte_spans.reshape(-1, 2)[-1, 1])
    src_grid = src_ad.tokenize(text)
    n_s = source_prefix_count(src_grid.byte_spans, cut)
    src_grid = _crop_grid(src_grid, n_s)

    # Untimed: the source already holds its cache (rotated) on the serving GPU.
    with torch.no_grad():
        src_cache = src_ad.capture(src_grid)
        tgt_cache = tgt_ad.capture(tgt_grid)
    src_cache = replace(src_cache, kv=src_cache.kv.to(dev))
    native_rot = tgt_cache.kv[..., :past, :].to(dev)
    tgt_tmpl = replace(tgt_cache, kv=torch.zeros_like(tgt_cache.kv).to(dev), rope_applied=False)
    ids = ids_full[: past + 1]
    tgt_model = tgt_ad.loaded.model

    # Cold receiver prefill of the same past+1 tokens: all logits (eager attention), and
    # last-position logits only (what a server computing the first token needs).
    with torch.no_grad():
        _, cold_ms = _timed(lambda: tgt_model(ids.unsqueeze(0), use_cache=True))
        _, cold_last_ms = _timed(
            lambda: forward_last_logit(tgt_model, ids.unsqueeze(0), use_cache=True)
        )

    # Handoff, every stage timed.
    stripped, strip_ms = _timed(lambda: _strip_cache_k(src_cache, src_ad))
    src_stripped = replace(src_cache, kv=stripped, rope_applied=False)
    op = operator_for_caches(src_stripped, tgt_tmpl, "endpoint")
    (gk, gv), transport_ms = _timed(lambda: gather_kv(stripped[:, 0], stripped[:, 1], op))
    mapped, map_ms = _timed(lambda: fast_map_kv(tgt_tmpl.kv, gk, gv, cbundle))
    cand, rope_ms = _timed(
        lambda: reapply_target_rope(replace(tgt_tmpl, kv=mapped[..., :past, :]), tgt_ad)
    )
    pkv, inject_ms = _timed(lambda: to_past_key_values_for_model(cand, tgt_model))
    tok = ids[past : past + 1].reshape(1, 1)
    kw = decode_step_kwargs(past, dev)
    kw.pop("attention_mask", None)
    with torch.no_grad():
        _, boot_ms = _timed(lambda: tgt_model(tok, past_key_values=pkv, use_cache=True, **kw))
    stages = {
        "strip_ms": strip_ms,
        "transport_ms": transport_ms,
        "map_ms": map_ms,
        "rope_ms": rope_ms,
        "inject_ms": inject_ms,
        "bootstrap_ms": boot_ms,
    }

    # Untimed: quality of the same handoff on the next HANDOFF_SCORED real tokens.
    step = ids_full[past : past + HANDOFF_SCORED]
    labels = ids_full[past + 1 : past + 1 + HANDOFF_SCORED]
    quality = {
        "native": _score(tgt_model, step, labels, _pkv(native_rot, tgt_model), past),
        "kvport": _score(tgt_model, step, labels, _pkv(cand.kv, tgt_model), past),
        "cold": _score(tgt_model, step, labels, None, past),
    }
    return {
        "past": past,
        "n_source_tokens": n_s,
        "stages": stages,
        "ttft_ms": sum(stages.values()),
        "cold_ms": cold_ms,
        "cold_last_ms": cold_last_ms,
        "nll1": {a: float(q["nll"][0]) for a, q in quality.items()},
        "nll16": {a: float(q["nll"].mean()) for a, q in quality.items()},
        "ids": ids.cpu(),
    }


def handoff_contexts(texts: list[str]) -> list[str]:
    """Join ``DOC_JOIN`` documents per context, entering the first one a third of the way
    in. Each document is 1024 Llama tokens, so joining whole documents puts a document
    boundary exactly at 1024, 2048, ... and the tokens scored after a handoff at those
    lengths would start an unrelated document (prefix uninformative, native ~ cold)."""
    out = []
    for j in range(0, len(texts) - DOC_JOIN + 1, DOC_JOIN):
        docs = texts[j : j + DOC_JOIN]
        out.append("\n\n".join([docs[0][len(docs[0]) // 3 :], *docs[1:]]))
    return out


def run_handoff_latency_shard(shard_i: int, n_shards: int = 2, n_docs: int = HANDOFF_DOCS) -> dict:
    from kvport.cloud.capture import _load_texts
    from kvport.cloud.frozen_eval import features_root_path, verify_frozen_candidate
    from kvport.mappers.bundle import load_bundle
    from kvport.mappers.compiled import compile_bundle
    from kvport.model_io.base import forward_last_logit
    from kvport.provenance import default_manifest, validate_manifest

    t0 = time.perf_counter()
    validate_manifest(default_manifest(gpu_type="H100"))
    reg = verify_frozen_candidate()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts = [r["text"] for r in _load_texts() if r.get("split") == "dev"]
    contexts = handoff_contexts(texts)
    out: dict[str, Any] = {"shard": shard_i, "directions": {}}
    for direction, (src_m, tgt_m) in _directions(shard_i, n_shards):
        src_ad = _load_adapter(src_m, device)
        tgt_ad = _load_adapter(tgt_m, device)
        dev = next(tgt_ad.loaded.model.parameters()).device
        bundle = load_bundle(features_root_path() / "bundles" / reg["bundles"][direction]["stem"])
        cbundle = compile_bundle(bundle, dev)
        del bundle
        rows: dict[int, list[dict[str, Any]]] = {p: [] for p in HANDOFF_PASTS}
        for past in HANDOFF_PASTS:
            used = 0
            for text in contexts:
                if len(rows[past]) >= n_docs:
                    break
                r = _handoff_once(
                    src_ad=src_ad, tgt_ad=tgt_ad, cbundle=cbundle, text=text, past=past, dev=dev
                )
                if r is None:
                    continue
                used += 1
                if used > HANDOFF_WARMUP:
                    rows[past].append(r)
            print(
                f"handoff-eval handoff {direction} past={past}: {len(rows[past])} docs", flush=True
            )
        del src_ad, tgt_ad, cbundle
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Same contexts, receiver reloaded with SDPA attention: the fastest native prefill.
        sdpa = _load_adapter(tgt_m, device, attn="sdpa").loaded.model
        for past in HANDOFF_PASTS:
            for j, r in enumerate(rows[past]):
                ids = r.pop("ids").to(dev)
                with torch.no_grad():
                    if j == 0:  # warm the kernels for this length
                        sdpa(ids.unsqueeze(0), use_cache=True)
                    _, r["cold_sdpa_ms"] = _timed(
                        lambda ids=ids, m=sdpa: m(ids.unsqueeze(0), use_cache=True)
                    )
                    _, r["cold_sdpa_last_ms"] = _timed(
                        lambda ids=ids, m=sdpa: forward_last_logit(
                            m, ids.unsqueeze(0), use_cache=True
                        )
                    )
        del sdpa
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out["directions"][direction] = {
            "src": src_m,
            "tgt": tgt_m,
            "rows": {str(p): v for p, v in rows.items()},
        }
    out["elapsed_s"] = time.perf_counter() - t0
    return out


def run_handoff_latency_finalize(
    parts: list[dict[str, Any]], *, repo: Path | None = None, out_name: str = "handoff_latency"
) -> dict:
    repo = repo or _repo()
    rng = np.random.default_rng(0)

    def med(xs: list[float]) -> float:
        return float(np.median(xs)) if xs else float("nan")

    summary: dict[str, Any] = {"elapsed_s": [p.get("elapsed_s") for p in parts], "directions": {}}
    for p in parts:
        for direction, blob in (p.get("directions") or {}).items():
            by_len: dict[str, Any] = {}
            for past, rows in blob["rows"].items():
                if not rows:
                    continue
                stages = {k: med([r["stages"][k] for r in rows]) for k in rows[0]["stages"]}
                ttft = med([r["ttft_ms"] for r in rows])
                cold = med([r["cold_ms"] for r in rows])
                entry = {
                    "n": len(rows),
                    "stages_ms": stages,
                    "ttft_ms": ttft,
                    "cold_ms": cold,
                    "speedup": cold / ttft if ttft > 0 else float("nan"),
                    "n_source_tokens_median": med([float(r["n_source_tokens"]) for r in rows]),
                }
                for key in ("cold_last_ms", "cold_sdpa_ms", "cold_sdpa_last_ms"):
                    if key in rows[0]:
                        entry[key] = med([r[key] for r in rows])
                        entry[f"speedup_vs_{key[:-3]}"] = entry[key] / ttft
                for key in ("nll1", "nll16"):
                    if key in rows[0]:
                        nat, kv, cold_q = (
                            np.array([r[key][a] for r in rows])
                            for a in ("native", "kvport", "cold")
                        )
                        entry[f"quality_{key}"] = {
                            "nll_native": float(nat.mean()),
                            "nll_cold": float(cold_q.mean()),
                            **_arm_stats(kv, cold_q, nat, rng),
                        }
                by_len[past] = entry
            summary["directions"][direction] = by_len
    (repo / "artifacts/manifests" / f"{out_name}.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary


__all__ = [
    "build_arms",
    "cumulative_from_windows",
    "handoff_contexts",
    "lcp_from_top1",
    "run_handoff_eval_finalize",
    "run_handoff_eval_shard",
    "run_handoff_latency_finalize",
    "run_handoff_latency_shard",
    "run_handoff_hellaswag_finalize",
    "run_handoff_hellaswag_shard",
    "run_handoff_prepare",
    "survival",
    "window_means",
]
