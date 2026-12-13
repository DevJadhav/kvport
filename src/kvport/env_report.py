"""Environment snapshot: torch/CUDA/cuDNN and (when present) Modal image digest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def collect_env(*, image_digest: str | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "torch": None,
        "cuda": None,
        "cudnn": None,
        "image_digest": image_digest,
    }
    try:
        import torch

        report["torch"] = torch.__version__
        report["cuda"] = torch.version.cuda
        report["cudnn"] = (
            int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None
        )
        report["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            report["gpu_name"] = torch.cuda.get_device_name(0)
            report["gpu_count"] = int(torch.cuda.device_count())
    except ImportError:
        pass
    return report


def write_env_json(path: Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = collect_env()
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def write_environment_report(path: Path, determinism: dict[str, Any]) -> dict[str, Any]:
    payload = collect_env()
    payload["determinism"] = determinism
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload
