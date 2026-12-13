"""Deterministic seeds and reference-run numerics (TF32 off)."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np


def set_determinism(seed: int) -> dict[str, Any]:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    report: dict[str, Any] = {
        "seed": seed,
        "numpy": np.__version__,
        "tf32": False,
    }
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Shape-invariant GEMMs: do not split-K-accumulate bf16/fp16 partials.
        matmul = torch.backends.cuda.matmul
        if hasattr(matmul, "allow_bf16_reduced_precision_reduction"):
            matmul.allow_bf16_reduced_precision_reduction = False
            report["bf16_reduced_precision_reduction"] = False
        if hasattr(matmul, "allow_fp16_reduced_precision_reduction"):
            matmul.allow_fp16_reduced_precision_reduction = False
            report["fp16_reduced_precision_reduction"] = False
        sdp = getattr(torch.backends.cuda, "enable_flash_sdp", None)
        if callable(sdp):
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            report["math_sdp"] = True
        report["torch"] = torch.__version__
        report["cuda"] = torch.version.cuda
        report["cudnn"] = (
            torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        )
    except ImportError:
        report["torch"] = None
    return report
