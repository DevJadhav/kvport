"""Fail-closed single-wave GPU lease. Heartbeat 60s; stale after 10 min."""

from __future__ import annotations

import json
import time
from pathlib import Path

from kvport.resources import ResourceError, validate_wave

STALE_S = 600
HEARTBEAT_S = 60


class LeaseError(RuntimeError):
    pass


class WaveLease:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read(self) -> dict | None:
        if not self.path.exists():
            return None
        return json.loads(self.path.read_text())

    def acquire(self, wave: str, gpu_units: int, now: float | None = None) -> None:
        now = time.time() if now is None else now
        cur = self._read()
        if cur is not None:
            age = now - float(cur["heartbeat"])
            if age <= STALE_S:
                raise LeaseError(f"wave {cur['wave']} still holds the lease")
            # stale: reclaim
        if gpu_units > 10:
            raise ResourceError(f"lease would grant {gpu_units} > 10 GPUs")
        self.path.write_text(
            json.dumps({"wave": wave, "gpu_units": gpu_units, "heartbeat": now, "acquired": now})
        )

    def heartbeat(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        cur = self._read()
        if cur is None:
            raise LeaseError("no active lease")
        cur["heartbeat"] = now
        self.path.write_text(json.dumps(cur))

    def release(self) -> None:
        if self.path.exists():
            self.path.unlink()

    def observed_maximum(self) -> int:
        cur = self._read()
        return int(cur["gpu_units"]) if cur else 0


def launch_wave(lease: WaveLease, wave_cfg: dict, wave_name: str) -> None:
    validate_wave(wave_cfg, cap=10)
    units = int(wave_cfg.get("gpus_per_container") or 0) * int(wave_cfg.get("max_containers") or 0)
    lease.acquire(wave_name, units)
