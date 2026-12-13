#!/usr/bin/env python3
"""Driver-side spend guard for Modal jobs.

Every job is reserved in a ledger at its worst case before it is spawned and settled
at its estimated cost when it returns. A launch that would push settled + open
worst-case spend past the hard stop is refused. The ledger is an estimate from
in-function wall-clock; reconcile it against ``modal billing report``.

    python scripts/modal_budget.py            # print the ledger total
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = ROOT / "artifacts" / "manifests" / "modal_budget.json"

# `modal billing rates`, 2026-10-03
GPU_USD_H = {"A100-80GB": 2.50, "H100": 3.95}
MEM_USD_GIB_H = 0.008
CPU_USD_CORE_H = 0.0473
ASSUMED_CORES = 2.0
STARTUP_S = 90.0  # container start, image pull and scale-down: billed, not in elapsed_s
HARD_STOP_USD = 30.0


class BudgetError(RuntimeError):
    pass


def rate_usd_h(gpu: str | None, memory_mib: int, cores: float = ASSUMED_CORES) -> float:
    """Hourly cost of one container: GPU + reserved memory + CPU."""
    if gpu is not None and gpu not in GPU_USD_H:
        raise BudgetError(f"no rate for GPU {gpu!r}")
    return (
        (GPU_USD_H[gpu] if gpu else 0.0)
        + MEM_USD_GIB_H * memory_mib / 1024
        + CPU_USD_CORE_H * cores
    )


def cost_usd(seconds: float, rate: float) -> float:
    return seconds * rate / 3600.0


class Ledger:
    def __init__(self, path: Path = LEDGER_PATH, hard_stop_usd: float = HARD_STOP_USD):
        self.path = Path(path)
        self.hard_stop_usd = hard_stop_usd

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Exclusive lock for a read-modify-write: two drivers launched together once
        interleaved their writes and left the file unparseable."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix(".lock"), "w") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"hard_stop_usd": self.hard_stop_usd, "entries": []}
        return json.loads(self.path.read_text())

    def _write(self, data: dict[str, Any]) -> None:
        data["hard_stop_usd"] = self.hard_stop_usd
        data["total_usd"] = round(self._total(data), 4)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, self.path)  # atomic: a reader never sees a partial file

    @staticmethod
    def _total(data: dict[str, Any]) -> float:
        # an entry that never settled is charged at its worst case
        return float(
            sum(
                e["cost_usd"] if e["status"] != "open" else e["worst_case_usd"]
                for e in data["entries"]
            )
        )

    def spent(self) -> float:
        return self._total(self._read())

    def reserve(
        self,
        *,
        job: str,
        gpu: str | None,
        memory_mib: int,
        containers: int,
        max_seconds: float,
        note: str = "",
    ) -> int:
        """Record a job at ``containers * max_seconds`` and return its entry id."""
        rate = rate_usd_h(gpu, memory_mib)
        worst = containers * cost_usd(max_seconds + STARTUP_S, rate)
        with self._locked():
            data = self._read()
            spent = self._total(data)
            if spent + worst > self.hard_stop_usd:
                raise BudgetError(
                    f"{job}: spent ${spent:.2f} + worst case ${worst:.2f} "
                    f"exceeds the ${self.hard_stop_usd:.2f} hard stop"
                )
            data["entries"].append(
                {
                    "id": len(data["entries"]),
                    "job": job,
                    "note": note,
                    "gpu": gpu,
                    "memory_mib": memory_mib,
                    "containers": containers,
                    "max_seconds": max_seconds,
                    "rate_usd_h": round(rate, 4),
                    "worst_case_usd": round(worst, 4),
                    "status": "open",
                    "cost_usd": None,
                    "elapsed_s": None,
                    "call_ids": [],
                    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
            )
            self._write(data)
            return len(data["entries"]) - 1

    def attach_calls(self, entry_id: int, call_ids: list[str]) -> None:
        with self._locked():
            data = self._read()
            data["entries"][entry_id]["call_ids"] = list(call_ids)
            self._write(data)

    def settle(self, entry_id: int, elapsed_s: list[float], status: str = "settled") -> float:
        """Close an entry with per-container wall-clock seconds; returns its cost."""
        with self._locked():
            data = self._read()
            e = data["entries"][entry_id]
            cost = sum(cost_usd(s + STARTUP_S, e["rate_usd_h"]) for s in elapsed_s)
            e.update(
                status=status,
                elapsed_s=[round(float(s), 1) for s in elapsed_s],
                cost_usd=round(cost, 4),
                ended_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            )
            self._write(data)
            return cost


def main() -> int:
    led = Ledger()
    data = led._read()
    for e in data["entries"]:
        cost = e["cost_usd"] if e["status"] != "open" else e["worst_case_usd"]
        print(f"{e['id']:>3} {e['status']:<9} ${cost:6.2f}  {e['job']}  {e['note']}")
    print(f"total ${led.spent():.2f} of ${data.get('hard_stop_usd', HARD_STOP_USD):.2f} hard stop")
    return 0


if __name__ == "__main__":
    sys.exit(main())
