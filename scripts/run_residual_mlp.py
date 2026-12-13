#!/usr/bin/env python3
"""Fit the residual MLP on a receiver-layer band, then re-run the cross-family eval so the
mlp_k12_endpoint condition is scored against the ridge.

    python scripts/run_residual_mlp.py fit   # residual_mlp_shard x8 -> residual_mlp_finalize
    python scripts/run_residual_mlp.py eval  # cross_family_eval_shard x10 -> cross_family_finalize
    python scripts/run_residual_mlp.py all --experiment band_8_15

``--experiment band_8_15`` trains receiver layers 8-15 in both directions
(configs/mapper/residual_mlp_band.yaml). Without it only Qwen3 -> Llama layers 2-9 are trained.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "modal"))
sys.path.insert(0, str(ROOT / "scripts"))

from kvport.cloud.residual_mlp import BAND_EXPERIMENT  # noqa: E402
from run_cross_family import _join, _spawn, finalize_eval, run_wave  # noqa: E402

MANIFESTS = ROOT / "artifacts" / "manifests"
MLP_SHARDS = 8
EVAL_SHARDS = 10


def _stem(experiment: str) -> str:
    return "residual_mlp_band" if experiment else "residual_mlp"


def _write(name: str, body: Any) -> None:
    (MANIFESTS / name).write_text(json.dumps(body, indent=2, default=str) + "\n")


def run_fit(experiment: str = "") -> list[dict[str, Any]]:
    from modal import Function

    stem = _stem(experiment)
    ids = _spawn("residual_mlp_shard", MLP_SHARDS, experiment)
    _write(f"{stem}_shard_calls.json", {"call_ids": ids})
    parts = _join(ids)
    _write(f"{stem}_shard_parts.json", parts)
    out = Function.from_name("kvport", "residual_mlp_finalize").remote(parts, experiment)
    _write(f"{stem}_fit.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "targets"}, indent=2, default=str))
    return parts


def run_eval(experiment: str = "") -> dict[str, Any]:
    parts = run_wave("cross_family_eval_shard", "cross_family", EVAL_SHARDS, experiment)
    if experiment:
        _write(f"{_stem(experiment)}_eval_parts.json", parts)
    out = finalize_eval(parts, experiment)
    print(json.dumps(out, indent=2, default=str))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Residual-MLP fit and evaluation on Modal.")
    ap.add_argument("cmd", nargs="?", default="all", choices=["fit", "eval", "all"])
    ap.add_argument("--experiment", default="", choices=["", BAND_EXPERIMENT])
    args = ap.parse_args(argv)
    if args.cmd in ("fit", "all"):
        run_fit(args.experiment)
    if args.cmd in ("eval", "all"):
        run_eval(args.experiment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
