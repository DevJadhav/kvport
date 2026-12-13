"""handoff-eval pure helpers: overlap before divergence, window means, survival."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kvport.cloud.handoff_eval import (
    WINDOWS,
    _first_divergence,
    cumulative_from_windows,
    lcp_from_top1,
    survival,
    window_means,
)

pytestmark = pytest.mark.cpu


def test_first_divergence() -> None:
    assert _first_divergence([1, 2, 3], [1, 2, 3]) == 3
    assert _first_divergence([1, 2, 3], [1, 9, 3]) == 1
    assert _first_divergence([1, 2, 3], [9, 2, 3]) == 0
    assert _first_divergence([1, 2], [1, 2, 3]) == 2


def test_lcp_from_top1_stops_at_first_miss() -> None:
    assert lcp_from_top1([1, 1, 0, 1]) == 2
    assert lcp_from_top1([1, 1, 1]) == 3
    assert lcp_from_top1([0, 1]) == 0
    assert lcp_from_top1([]) == 0


def test_lcp_margin_skips_near_ties_only() -> None:
    top1 = [1, 0, 1, 0, 1]
    margin = [5.0, 0.2, 5.0, 3.0, 5.0]
    # the miss at index 1 is a near-tie (0.2 < 1.0); the one at index 3 is confident
    assert lcp_from_top1(top1, margin, tau=1.0) == 3
    assert lcp_from_top1(top1, margin, tau=0.0) == 1
    assert lcp_from_top1(top1, margin, tau=10.0) == 5


def test_window_means_clip_to_available_length() -> None:
    x = torch.arange(40, dtype=torch.float32)
    got = window_means(x)
    assert got[0] == 0.0
    assert got[1] == pytest.approx(x[1:16].mean().item())
    assert got[2] == pytest.approx(x[16:32].mean().item())
    assert got[3] == pytest.approx(x[32:40].mean().item())  # partial window
    assert got[4] is None and got[5] is None
    assert window_means(x, 20)[2] == pytest.approx(x[16:20].mean().item())
    assert len(got) == len(WINDOWS)


@pytest.mark.parametrize("h", [1, 16, 32, 64, 128, 256])
def test_cumulative_from_windows_matches_direct_mean(h: int) -> None:
    x = torch.rand(256, generator=torch.Generator().manual_seed(0))
    win = window_means(x)
    assert cumulative_from_windows(win, 256, h) == pytest.approx(x[:h].mean().item(), rel=1e-5)


def test_cumulative_is_none_when_horizon_not_covered() -> None:
    x = torch.rand(40)
    win = window_means(x)
    assert cumulative_from_windows(win, 40, 32) is not None
    assert cumulative_from_windows(win, 40, 64) is None


def test_survival_is_fraction_reaching_each_length() -> None:
    s = survival(np.array([0, 1, 4, 16, 256]))
    assert s["1"] == pytest.approx(0.8)
    assert s["4"] == pytest.approx(0.6)
    assert s["16"] == pytest.approx(0.4)
    assert s["256"] == pytest.approx(0.2)
    assert survival(np.array([])) == {}
