"""Stratified aggregator by primary mismatch class and layer band."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from kvport.metrics.stats import paired_bootstrap_ci

MIN_TOKENS = 500


def stratified_means(
    values: np.ndarray,
    labels: np.ndarray,
    min_bucket: int = MIN_TOKENS,
    *,
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, dict[str, float | str]]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for v, lab in zip(values, labels, strict=True):
        buckets[str(lab)].append(float(v))
    out: dict[str, dict[str, float | str]] = {}
    total = 0.0
    n_total = 0
    for lab, xs in buckets.items():
        arr = np.asarray(xs, dtype=np.float64)
        n_total += len(xs)
        total += float(arr.sum())
        if len(xs) < min_bucket:
            out[lab] = {"status": "INSUFFICIENT", "n": len(xs)}
        else:
            ci = paired_bootstrap_ci(arr, n_boot=n_boot, seed=seed)
            out[lab] = {
                "mean": float(arr.mean()),
                "n": len(xs),
                "status": "ok",
                "ci_low": ci.low,
                "ci_high": ci.high,
            }
    out["__all__"] = {"mean": total / max(n_total, 1), "n": n_total, "status": "ok"}
    return out


def write_strata_csv(path: Path, strata: dict[str, dict[str, float | str]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["label,status,n,mean,ci_low,ci_high"]
    for lab, row in strata.items():
        lines.append(
            ",".join(
                [
                    lab,
                    str(row.get("status", "")),
                    str(row.get("n", "")),
                    str(row.get("mean", "")),
                    str(row.get("ci_low", "")),
                    str(row.get("ci_high", "")),
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n")
