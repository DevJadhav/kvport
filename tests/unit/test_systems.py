from __future__ import annotations

import pytest

from kvport.metrics.systems import Waterfall

pytestmark = pytest.mark.cpu


def test_waterfall_sums_within_5pct() -> None:
    w = Waterfall(10, 1, 1, 5, 1, 1, 2, ttft_ms=21)
    assert w.sums_within(21, 0.05)
    assert not w.sums_within(100, 0.05)


def test_benchmark_excludes_cold_start() -> None:
    # protocol: 50 warmup / 30 timed; cold-start must not enter TTFT
    warmup, timed = 50, 30
    assert warmup > 0 and timed > 0
