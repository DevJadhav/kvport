#!/usr/bin/env python3
"""Similarity of free-run continuations to the ground-truth text and to native (CPU).

Reads a handoff-eval parts file and, per direction and horizon, compares the greedy
continuation decoded from each cache (native prefill, KVPort, no cache) with

* the real document continuation of the same length, and
* the native-prefill continuation.

Reported as means, as a paired difference from native with a document bootstrap, and
against a shuffled-document floor (the same texts paired with a different document).

    python scripts/score_similarity.py artifacts/manifests/handoff_eval_fineweb_dev_full_parts.json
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

from kvport.metrics.stats import paired_bootstrap_ci  # noqa: E402
from kvport.metrics.text_sim import (  # noqa: E402
    EMBED_MODEL,
    derangement,
    embed,
    load_embedder,
    paired_cosine,
    rouge_l_f1,
    unigram_f1,
)

ARMS = ("native", "kvport", "cold")


def _ci(x: np.ndarray) -> dict[str, Any]:
    b = paired_bootstrap_ci(x, n_boot=5000)
    return {"mean": b.mean, "ci95": [b.low, b.high], "n": b.n}


def _pairs(score: Any, a: list[str], b: list[str]) -> np.ndarray:
    return np.array([score(x, y) for x, y in zip(a, b, strict=True)])


def horizon_stats(rows: list[dict[str, Any]], h: str, model: Any, seed: int = 0) -> dict | None:
    """All metrics at one horizon over the documents that have every text."""
    rows = [r for r in rows if all(h in r["text"].get(a, {}) for a in (*ARMS, "ref"))]
    if len(rows) < 2:
        return None
    text = {a: [r["text"][a][h] for r in rows] for a in (*ARMS, "ref")}
    perm = derangement(len(rows), seed)
    out: dict[str, Any] = {"n": len(rows)}

    emb = {a: embed(t, model) for a, t in text.items()} if model is not None else {}
    scorers: dict[str, Any] = {"rouge_l": rouge_l_f1, "unigram_f1": unigram_f1}
    if emb:
        scorers = {"cosine": None, **scorers}
    for name, fn in scorers.items():

        def sim(a: str, b: str, shuffle: bool = False, fn: Any = fn) -> np.ndarray:
            if fn is None:
                eb = emb[b][perm] if shuffle else emb[b]
                return paired_cosine(emb[a], eb)
            tb = [text[b][i] for i in perm] if shuffle else text[b]
            return _pairs(fn, text[a], tb)

        vs_ref = {a: sim(a, "ref") for a in ARMS}
        vs_nat = {a: sim(a, "native") for a in ("kvport", "cold")}
        out[name] = {
            "vs_ground_truth": {a: _ci(v) for a, v in vs_ref.items()},
            "vs_ground_truth_shuffled_floor": _ci(sim("native", "ref", shuffle=True)),
            "delta_vs_native_on_ground_truth": {
                a: _ci(vs_ref[a] - vs_ref["native"]) for a in ("kvport", "cold")
            },
            "kvport_minus_cold_on_ground_truth": _ci(vs_ref["kvport"] - vs_ref["cold"]),
            "vs_native": {a: _ci(v) for a, v in vs_nat.items()},
            "vs_native_shuffled_floor": _ci(sim("native", "native", shuffle=True)),
            "kvport_minus_cold_vs_native": _ci(vs_nat["kvport"] - vs_nat["cold"]),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("parts")
    ap.add_argument("--no-embed", action="store_true", help="lexical metrics only")
    ap.add_argument("--embed-model", default=EMBED_MODEL)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    parts_path = Path(args.parts)
    parts = json.loads(parts_path.read_text())
    model = None if args.no_embed else load_embedder(args.embed_model)
    summary: dict[str, Any] = {
        "source": parts_path.name,
        "embed_model": None if args.no_embed else args.embed_model,
        "directions": {},
    }
    for p in parts:
        for direction, blob in (p.get("directions") or {}).items():
            rows = [r for r in blob.get("rows") or [] if "text" in r]
            by_h = {}
            for h in sorted({h for r in rows for h in r["text"]["native"]}, key=int):
                st = horizon_stats(rows, h, model)
                if st is not None:
                    by_h[h] = st
                    print(f"{direction} h={h}: n={st['n']}", flush=True)
            summary["directions"][direction] = by_h
    name = parts_path.name.removesuffix("_parts.json").replace(
        "handoff_eval_", "handoff_similarity_"
    )
    out = Path(args.out) if args.out else ROOT / "artifacts/manifests" / f"{name}.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
