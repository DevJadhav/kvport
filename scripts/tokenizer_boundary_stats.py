#!/usr/bin/env python3
"""CPU-only tokenizer-boundary statistics for endpoint transport, both directions.

Uses the pinned tokenizers (needs HF access for Llama-3.1). Two geometries:

* ``matched`` (default): the source is every token ending at or before the receiver
  prefix's last byte — what a live handoff sees.
* ``stored``: the capture geometry — text cut at 1024 receiver (Llama) content
  tokens, then *each* model's grid cropped to 1024 tokens. The source tokenizer that
  emits more tokens per byte then stops short of the receiver prefix, leaving an
  uncovered tail (``kvport.transport.coverage``).

    python scripts/tokenizer_boundary_stats.py [--n 200]
    python scripts/tokenizer_boundary_stats.py --geometry stored --texts dev_texts.jsonl \\
        --split dev --join artifacts/manifests/residual_mlp_band_eval_parts.json \\
        --diag rope_position_diag.json
    python scripts/tokenizer_boundary_stats.py --stress
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvport.config import load_model_config  # noqa: E402
from kvport.transport.coverage import uncovered_tail  # noqa: E402
from kvport.transport.endpoint import endpoint_indices  # noqa: E402
from kvport.transport.utf8 import SpanError, tokenize_with_hf  # noqa: E402

MAX_TOKENS = 1022
SEQ_LEN = 1024
PREFIX_LENS = (32, 128, 256, 512, 768, 850, 900, 950, 1000, 1015, 1023)
MODELS = ("qwen3_8b_base", "llama31_8b")
DIRECTIONS = (("qwen3_8b_base", "llama31_8b"), ("llama31_8b", "qwen3_8b_base"))
RECEIVER = "llama31_8b"  # capture truncates by the Llama tokenizer


def load_tok(name: str):
    from transformers import AutoTokenizer

    cfg = load_model_config(name)
    return AutoTokenizer.from_pretrained(cfg.tokenizer_repo_id, revision=cfg.tokenizer_revision)


def direction_stats(spans_s: np.ndarray, spans_t: np.ndarray) -> dict[str, float]:
    import torch

    idx = endpoint_indices(torch.as_tensor(spans_s), torch.as_tensor(spans_t)).numpy()
    t_ok = spans_t[:, 0] >= 0
    s_ok = spans_s[:, 0] >= 0
    j = np.flatnonzero(t_ok & (idx >= 0))
    i = idx[j]
    lag = spans_t[j, 1] - spans_s[i, 1]
    n_tgt = int(t_ok.sum())
    _, first = np.unique(i, return_index=True)
    repeated = len(i) - len(first)
    return {
        "n_target_tokens": n_tgt,
        "n_source_tokens": int(s_ok.sum()),
        "exact_endpoint": int((lag == 0).sum()),
        "lag_sum": float(lag.sum()),
        "lag_gt8": int((lag > 8).sum()),
        "lag_max": float(lag.max()) if lag.size else 0.0,
        "last_row_lagged": int(lag.size > 0 and lag[-1] > 0),
        "repeated": int(repeated),
        "source_dropped": int(s_ok.sum() - len(first)),
        "empty_rows": int(n_tgt - len(j)),
    }


def _rates(a: dict[str, float], n_docs: int) -> dict[str, float]:
    n = a["n_target_tokens"]
    return {
        "exact_endpoint_rate": a["exact_endpoint"] / n,
        "mean_byte_lag": a["lag_sum"] / n,
        "max_byte_lag": a["lag_max"],
        "frac_lag_gt8_bytes": a["lag_gt8"] / n,
        "repeated_source_rate": a["repeated"] / n,
        "source_dropped_rate": a["source_dropped"] / a["n_source_tokens"],
        "empty_row_rate": a["empty_rows"] / n,
        "frac_docs_last_row_lagged": a["last_row_lagged"] / n_docs,
        "tokens_per_doc_source": a["n_source_tokens"] / n_docs,
        "tokens_per_doc_target": n / n_docs,
    }


def _accumulate(acc: dict[str, float], d: dict[str, float]) -> None:
    for k, v in d.items():
        acc[k] = max(acc.get(k, 0.0), v) if k == "lag_max" else acc.get(k, 0) + v


def _grids(toks: dict[str, Any], text: str) -> dict[str, np.ndarray]:
    return {n: tokenize_with_hf(t, text, n).byte_spans[0].numpy() for n, t in toks.items()}


def _load_rows(path: Path, split: str | None, n: int | None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    for i, r in enumerate(rows):
        r.setdefault("index", i)
    if split:
        rows = [r for r in rows if r.get("split") == split]
    return rows[:n] if n else rows


def _stored_text(text: str, toks: dict[str, Any]) -> str | None:
    """capture corpus rule: cut at SEQ_LEN receiver content tokens; skip shorter docs."""
    from kvport.data.cross_family import n_content_tokens, truncate_to_receiver_bytes

    cut = truncate_to_receiver_bytes(text, toks[RECEIVER], SEQ_LEN, RECEIVER)
    if n_content_tokens(tokenize_with_hf(toks[RECEIVER], cut, RECEIVER)) < SEQ_LEN:
        return None
    return cut


def _pooled_recovery(floor: np.ndarray, cand: np.ndarray, ceil: np.ndarray) -> float | None:
    gap = float(floor.mean() - ceil.mean()) if floor.size else 0.0
    return float((floor.mean() - cand.mean()) / gap) if abs(gap) > 1e-6 else None


def _frac_worse(cand: np.ndarray, floor: np.ndarray) -> float | None:
    return float((cand > floor).mean()) if cand.size else None


def _split_by_tail(
    tail: np.ndarray, floor: np.ndarray, cand: np.ndarray, ceil: np.ndarray
) -> dict[str, Any]:
    from scipy import stats

    cov, unc = tail == 0, tail > 0
    rho = stats.spearmanr(tail, cand - ceil).statistic if np.ptp(tail) > 0 else float("nan")
    return {
        "n": int(tail.size),
        "n_covered": int(cov.sum()),
        "n_uncovered": int(unc.sum()),
        "recovery_all": _pooled_recovery(floor, cand, ceil),
        "recovery_covered_docs": _pooled_recovery(floor[cov], cand[cov], ceil[cov]),
        "recovery_uncovered_docs": _pooled_recovery(floor[unc], cand[unc], ceil[unc]),
        "frac_worse_than_cold_covered": _frac_worse(cand[cov], floor[cov]),
        "frac_worse_than_cold_uncovered": _frac_worse(cand[unc], floor[unc]),
        "spearman_tail_vs_excess_nll": float(rho),
    }


def run_corpus(args: argparse.Namespace, toks: dict[str, Any]) -> dict[str, Any]:
    from kvport.cloud.cross_family import eval_past_len

    rows = _load_rows(Path(args.texts), args.split, None if args.geometry == "stored" else args.n)
    acc: dict[str, dict[str, float]] = {}
    per_doc: dict[str, list[dict[str, Any]]] = {}
    n_used = 0
    for r in rows:
        if args.n and n_used >= args.n:
            break
        text = r["text"]
        if args.geometry == "stored":
            text = _stored_text(text, toks)
            if text is None:
                continue
        n_used += 1
        grids = _grids(toks, text)
        for src, tgt in DIRECTIONS:
            key = f"{src}_to_{tgt}"
            if args.geometry == "stored":
                ss, st_full = grids[src][:SEQ_LEN], grids[tgt][:SEQ_LEN]
                past = eval_past_len(len(st_full), SEQ_LEN)
                st = st_full[:past]
                by_prefix = {}
                for p in PREFIX_LENS:
                    past_p = eval_past_len(len(st_full), SEQ_LEN, max_prefix=p)
                    by_prefix[p] = uncovered_tail(ss, st_full, past_p)["n_uncovered"]
            else:
                st = grids[tgt][: MAX_TOKENS + 1]
                cut = int(st[-1, 1])
                ss = grids[src]
                ss = ss[(ss[:, 1] <= cut) | (ss[:, 0] < 0)]
                past, by_prefix = len(st), {}
            _accumulate(acc.setdefault(key, {}), direction_stats(ss, st))
            tail = uncovered_tail(ss, st, past)
            per_doc.setdefault(key, []).append(
                {"index": int(r["index"]), **tail, "uncovered_by_prefix": by_prefix}
            )

    out: dict[str, Any] = {"n_docs": n_used, "geometry": args.geometry, "directions": {}}
    for key, a in acc.items():
        tails = np.array([d["n_uncovered"] for d in per_doc[key]])
        entry = _rates(a, n_used)
        entry["uncovered_tail"] = {
            "frac_docs": float((tails > 0).mean()),
            "median_rows": float(np.median(tails)),
            "mean_rows": float(tails.mean()),
            "max_rows": int(tails.max()),
        }
        if args.geometry == "stored":
            entry["uncovered_by_prefix"] = {
                str(p): {
                    "frac_docs": float(
                        np.mean([d["uncovered_by_prefix"][p] > 0 for d in per_doc[key]])
                    ),
                    "mean_rows": float(
                        np.mean([d["uncovered_by_prefix"][p] for d in per_doc[key]])
                    ),
                }
                for p in PREFIX_LENS
            }
        out["directions"][key] = entry

    if args.join:  # per-doc one-token NLLs from the cross-family eval parts
        parts = json.loads(Path(args.join).read_text())
        cells = {
            (c["direction"], int(c["doc"])): c
            for p in parts
            for c in p["rows"]
            if c.get("condition") == args.join_condition
        }
        for key, docs in per_doc.items():
            hit = [(d, cells[(key, d["index"])]) for d in docs if (key, d["index"]) in cells]
            if not hit:
                continue
            tail = np.array([d["n_uncovered"] for d, _ in hit])
            floor, cand, ceil = (
                np.array([c[k] for _, c in hit]) for k in ("nll_floor", "nll_cand", "nll_ceil")
            )
            out["directions"][key]["one_token_probe_by_coverage"] = _split_by_tail(
                tail, floor, cand, ceil
            )

    if args.diag:  # length sweep: per-doc NLLs at each transplanted prefix length
        diag = json.loads(Path(args.diag).read_text())["directions"]
        for key, docs in per_doc.items():
            if key not in diag:
                continue
            sweep: dict[str, Any] = {}
            for row in diag[key]["recovery_by_prefix_len"]:
                p, cells_p = int(row["prefix_len"]), row.get("per_doc") or []
                if len(cells_p) != len(docs) or p not in PREFIX_LENS:
                    continue  # diag rows are in dev-doc order; refuse a partial join
                tail = np.array([d["uncovered_by_prefix"][p] for d in docs])
                floor, cand, ceil = (
                    np.array([c[k] for c in cells_p]) for k in ("floor", "cand", "ceil")
                )
                sweep[str(p)] = _split_by_tail(tail, floor, cand, ceil)
            out["directions"][key]["length_sweep_by_coverage"] = sweep

    if args.per_doc:
        out["per_doc"] = per_doc
    return out


def run_stress(args: argparse.Namespace, toks: dict[str, Any]) -> dict[str, Any]:
    """Real-tokenizer transport statistics on the constructed stress slices."""
    from kvport.data.cross_family import STRESS_SLICES, stress_prompt

    out: dict[str, Any] = {"n_per_slice": args.n, "geometry": "matched", "slices": {}}
    for sl in STRESS_SLICES:
        acc: dict[str, dict[str, float]] = {}
        errors: list[str] = []
        overlap = {m: 0 for m in MODELS}
        n_tok = {m: 0 for m in MODELS}
        n_ok = 0
        for i in range(args.n):
            text = stress_prompt(sl, i)
            try:
                grids = _grids(toks, text)
            except SpanError as exc:
                errors.append(f"{i}: {exc}")
                continue
            n_ok += 1
            for m, sp in grids.items():
                c = sp[sp[:, 0] >= 0]
                n_tok[m] += len(c)
                # tokens that share bytes with their predecessor (partial-codepoint pieces)
                overlap[m] += int((c[1:, 0] < c[:-1, 1]).sum())
            for src, tgt in DIRECTIONS:
                stats = direction_stats(grids[src], grids[tgt])
                _accumulate(acc.setdefault(f"{src}_to_{tgt}", {}), stats)
        out["slices"][sl] = {
            "n_docs": n_ok,
            "span_errors": len(errors),
            "span_error_examples": errors[:3],
            "overlapping_span_rate": {m: overlap[m] / max(n_tok[m], 1) for m in MODELS},
            "directions": {k: _rates(a, n_ok) for k, a in acc.items()} if n_ok else {},
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--geometry", choices=("matched", "stored"), default="matched")
    ap.add_argument("--texts", default=str(ROOT / "release/calib/calibration_texts.jsonl"))
    ap.add_argument("--split", default=None, help="keep rows whose 'split' field equals this")
    ap.add_argument("--join", default=None, help="eval parts JSON with per-doc nll_* rows")
    ap.add_argument("--join-condition", default="ridge_k12_endpoint")
    ap.add_argument("--diag", default=None, help="rope_position_diag result.json")
    ap.add_argument("--per-doc", action="store_true", help="include per-doc rows in the output")
    ap.add_argument("--stress", action="store_true", help="run the stress slices, not a corpus")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    toks = {name: load_tok(name) for name in MODELS}
    if args.stress:
        out = run_stress(args, toks)
        default_out = "artifacts/manifests/tokenizer_boundary_stats_stress.json"
    else:
        out = run_corpus(args, toks)
        suffix = "" if args.geometry == "matched" else "_stored"
        default_out = f"artifacts/manifests/tokenizer_boundary_stats{suffix}.json"
    p = ROOT / (args.out or default_out)
    p.write_text(json.dumps(out, indent=2) + "\n")
    slim = {k: v for k, v in out.items() if k != "per_doc"}
    print(json.dumps(slim, indent=2))


if __name__ == "__main__":
    main()
