"""Paired bootstrap, Wilcoxon, t-test, Holm, unclipped recovery. Unit-tested on synthetics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class BootstrapCI:
    mean: float
    low: float
    high: float
    n: int


def recovery(
    ll_cand: np.ndarray, ll_floor: np.ndarray, ll_ceil: np.ndarray, min_gap: float = 1e-3
) -> dict:
    gap = ll_ceil - ll_floor
    keep = np.abs(gap) >= min_gap
    r = np.full_like(ll_cand, np.nan, dtype=np.float64)
    r[keep] = (ll_cand[keep] - ll_floor[keep]) / gap[keep]
    reasons = np.full(ll_cand.shape, "", dtype=object)
    reasons[~keep] = "min_abs_ll_gap"
    return {
        "recovery": r,
        "excluded": int((~keep).sum()),
        "n": int(keep.sum()),
        "mean": float(np.nanmean(r)) if keep.any() else float("nan"),
        "reasons": reasons,
        "denominators": gap,
    }


def paired_bootstrap_ci(
    x: np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapCI:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return BootstrapCI(mean=float(x.mean()), low=float(lo), high=float(hi), n=n)


def wilcoxon_signed(x: np.ndarray, y: np.ndarray) -> float:
    res = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
    return float(res.pvalue)


def paired_ttest(x: np.ndarray, y: np.ndarray) -> float:
    return float(stats.ttest_rel(x, y).pvalue)


def holm(pvalues: list[float], alpha: float = 0.05) -> list[bool]:
    m = len(pvalues)
    order = np.argsort(pvalues)
    reject = [False] * m
    for rank, i in enumerate(order, start=1):
        thresh = alpha / (m - rank + 1)
        if pvalues[i] <= thresh:
            reject[i] = True
        else:
            break
    return reject


def refuse_trendline(n_directions: int) -> None:
    if n_directions < 6:
        raise ValueError("correlation/trendline refused for n < 6 independent directions")
