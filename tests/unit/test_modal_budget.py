"""Spend guard: worst-case reservation, settlement, hard stop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.modal_budget import STARTUP_S, BudgetError, Ledger, cost_usd, rate_usd_h

pytestmark = pytest.mark.cpu


def test_rate_adds_gpu_memory_and_cpu() -> None:
    assert rate_usd_h("A100-80GB", 49_152) == pytest.approx(2.50 + 0.008 * 48 + 0.0473 * 2)
    assert rate_usd_h(None, 1024) == pytest.approx(0.008 + 0.0473 * 2)
    with pytest.raises(BudgetError):
        rate_usd_h("V100", 1024)


def test_open_entry_is_charged_at_worst_case(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "b.json", hard_stop_usd=30.0)
    rate = rate_usd_h("A100-80GB", 49_152)
    led.reserve(job="j", gpu="A100-80GB", memory_mib=49_152, containers=2, max_seconds=3600)
    assert led.spent() == pytest.approx(2 * cost_usd(3600 + STARTUP_S, rate), abs=1e-3)


def test_settle_replaces_worst_case_with_elapsed(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "b.json", hard_stop_usd=30.0)
    rate = rate_usd_h("H100", 49_152)
    eid = led.reserve(job="j", gpu="H100", memory_mib=49_152, containers=2, max_seconds=5400)
    cost = led.settle(eid, [600.0, 700.0])
    assert cost == pytest.approx(cost_usd(600 + STARTUP_S, rate) + cost_usd(700 + STARTUP_S, rate))
    assert led.spent() == pytest.approx(cost, abs=1e-3)


def test_launch_past_the_hard_stop_is_refused(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "b.json", hard_stop_usd=5.0)
    eid = led.reserve(job="a", gpu="A100-80GB", memory_mib=49_152, containers=1, max_seconds=3600)
    with pytest.raises(BudgetError):
        led.reserve(job="b", gpu="A100-80GB", memory_mib=49_152, containers=1, max_seconds=3600)
    led.settle(eid, [300.0])  # the first job came in cheap: now there is room
    led.reserve(job="b", gpu="A100-80GB", memory_mib=49_152, containers=1, max_seconds=3600)


def test_failed_job_still_counts(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "b.json")
    eid = led.reserve(job="a", gpu="A100-80GB", memory_mib=49_152, containers=1, max_seconds=3600)
    led.settle(eid, [1200.0], status="failed")
    assert led.spent() > 1.0
    assert Ledger(tmp_path / "b.json").spent() == pytest.approx(led.spent())  # persisted


def test_concurrent_reservations_do_not_corrupt_the_file(tmp_path: Path) -> None:
    import threading

    path = tmp_path / "b.json"

    def reserve(i: int) -> None:
        Ledger(path, hard_stop_usd=1e6).reserve(
            job=f"j{i}", gpu="A100-80GB", memory_mib=49_152, containers=1, max_seconds=60
        )

    threads = [threading.Thread(target=reserve, args=(i,)) for i in range(16)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    data = json.loads(path.read_text())  # still one valid JSON document
    assert sorted(e["job"] for e in data["entries"]) == sorted(f"j{i}" for i in range(16))
    assert [e["id"] for e in data["entries"]] == list(range(16))
