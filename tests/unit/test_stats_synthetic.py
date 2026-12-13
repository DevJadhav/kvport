from __future__ import annotations

import numpy as np
import pytest

from kvport.metrics.stats import (
    holm,
    paired_bootstrap_ci,
    paired_ttest,
    recovery,
    refuse_trendline,
    wilcoxon_signed,
)

pytestmark = pytest.mark.cpu


def test_recovery_endpoints() -> None:
    floor = np.array([-10.0, -8.0])
    ceil = np.array([-2.0, -2.0])
    r0 = recovery(floor.copy(), floor, ceil)
    r1 = recovery(ceil.copy(), floor, ceil)
    assert r0["recovery"][0] == pytest.approx(0.0)
    assert r1["recovery"][0] == pytest.approx(1.0)
    tight = recovery(np.array([-1.0]), np.array([-1.0]), np.array([-1.0]), min_gap=1e-3)
    assert tight["excluded"] == 1
    assert tight["reasons"][0] == "min_abs_ll_gap"


def test_bootstrap_on_synthetic_known_ci() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, size=4000)
    ci = paired_bootstrap_ci(x, n_boot=10_000, seed=0)
    se = 1 / np.sqrt(4000)
    analytic_width = 2 * 1.96 * se
    width = ci.high - ci.low
    assert abs(width - analytic_width) / analytic_width < 0.05


def test_holm_on_known_pvalues() -> None:
    reject = holm([0.01, 0.04, 0.03], alpha=0.05)
    # sorted 0.01 <= 0.05/3, then 0.03 > 0.05/2 → stop
    assert reject == [True, False, False]


def test_no_trendline_below_six_directions() -> None:
    with pytest.raises(ValueError):
        refuse_trendline(2)


def test_wilcoxon_runs() -> None:
    x = np.arange(20.0)
    y = x + 0.5
    p = wilcoxon_signed(x, y)
    assert 0 <= p <= 1
    assert p < 0.05


def test_paired_ttest_known_shift() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, size=80)
    y = x + 1.0 + rng.normal(0, 0.05, size=80)
    p = paired_ttest(x, y)
    assert p < 1e-6
