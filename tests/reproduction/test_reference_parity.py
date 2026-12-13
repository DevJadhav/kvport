"""Tensor parity between the aither-kvcache package and our implementation.

The package parameterizes ridge with a relative lambda
(lam_abs = lam_rel * trace(XtX_centered)/d). After exact conversion the two
solvers must agree to <= 1e-4 median coefficient discrepancy on 10 common
samples, and single-source layer rankings must match. Our implementation
remains authoritative. Capture/injection tensor parity on real
models is a GPU concern covered by the within-family stage.
"""

from __future__ import annotations

import numpy as np
import pytest

from kvport.mappers.layer_select import top_k_layers
from kvport.mappers.ridge import RidgeStats, center_stats, solve_ridge

pytestmark = pytest.mark.cpu


def _reference_mapper():
    return pytest.importorskip("aither_kvcache.kvtransfer.mapper")


def _common_samples(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((256, 24))
    w = rng.standard_normal((24, 8))
    y = x @ w + 0.1 * rng.standard_normal((256, 8)) + 0.5
    return x, y


def test_reference_parity_ridge_10_samples() -> None:
    mapper = _reference_mapper()
    lam_rel = 0.01
    discrepancies = []
    for seed in range(10):
        x, y = _common_samples(seed)
        theirs = mapper.GramStats.accumulate(x, y)
        w_ref, b_ref = mapper.solve_ridge(theirs, lam_rel)

        ours = RidgeStats.empty(x.shape[1], y.shape[1])
        ours.add(x, y)
        xtx_c, _, _, _ = center_stats(ours)
        lam_abs = lam_rel * float(np.trace(xtx_c)) / x.shape[1]
        sol = solve_ridge(ours, lam_abs, center=True)

        scale = max(float(np.abs(w_ref).max()), 1e-12)
        discrepancies.append(float(np.abs(sol.weight - w_ref).max()) / scale)
        discrepancies.append(float(np.abs(sol.bias - b_ref).max()) / scale)
    assert float(np.median(discrepancies)) <= 1e-4
    assert max(discrepancies) <= 1e-6  # exact after lambda conversion


def test_reference_parity_layer_ranking() -> None:
    mapper = _reference_mapper()
    rng = np.random.default_rng(7)
    n, block, layers = 512, 8, 3
    per_layer = [rng.standard_normal((n, block)) for _ in range(layers)]
    x_flat = np.concatenate(per_layer, axis=1)
    # Target is a function of layer 1 only: both selectors must rank it first.
    y = per_layer[1] @ rng.standard_normal((block, block))
    half = n // 2

    train = mapper.GramStats.accumulate(x_flat[:half], y[:half])
    val = mapper.GramStats.accumulate(x_flat[half:], y[half:])
    lm = mapper.fit_layer_map(
        train,
        val,
        target_layer=0,
        role="k",
        n_source_layers=layers,
        source_block=block,
        top_k=1,
        n_target_heads=1,
        head_dim=block,
        lambdas=(0.01,),
    )
    assert lm.source_layers == [1]

    r2 = np.zeros((layers, 1))
    for s in range(layers):
        stats = RidgeStats.empty(block, block)
        stats.add(per_layer[s][:half], y[:half])
        sol = solve_ridge(stats, 0.01, center=True)
        pred = per_layer[s][half:] @ sol.weight + sol.bias
        resid = ((y[half:] - pred) ** 2).sum()
        denom = ((y[half:] - y[half:].mean(axis=0)) ** 2).sum()
        r2[s, 0] = 1.0 - resid / denom
    ours = top_k_layers(r2, 1)
    assert ours[0] == [1]
