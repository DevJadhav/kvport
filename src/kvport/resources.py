"""Static Modal wave plan: gpus_per_container * max_containers <= project cap."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from kvport.config import SPECS

CAP_PATH = SPECS / "modal_resources.yaml"


class ResourceError(ValueError):
    pass


def load_wave_plan(path: Path | None = None) -> dict[str, Any]:
    with (path or CAP_PATH).open() as f:
        plan = yaml.safe_load(f)
    if not isinstance(plan, dict):
        raise ResourceError("wave plan must be a mapping")
    return plan


def wave_gpu_units(wave: dict[str, Any]) -> int:
    return int(wave.get("gpus_per_container") or 0) * int(wave.get("max_containers") or 0)


def validate_wave(wave: dict[str, Any], cap: int = 10) -> None:
    units = wave_gpu_units(wave)
    if units > cap:
        raise ResourceError(f"wave requests {units} GPUs > cap {cap}")


def trainer_may_mount(prefix: str) -> bool:
    return prefix != "test"


def validate_plan(plan: dict[str, Any] | None = None) -> dict[str, int]:
    plan = plan or load_wave_plan()
    cap = int(plan["project_gpu_cap"])
    units = {name: wave_gpu_units(wave) for name, wave in plan["waves"].items()}
    for name, n in units.items():
        if n > cap:
            raise ResourceError(f"{name} requests {n} GPUs > cap {cap}")
    return units
