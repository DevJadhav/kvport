from __future__ import annotations

import numpy as np
import pytest

from kvport.determinism import set_determinism

pytestmark = pytest.mark.cpu


def test_two_runs_same_seed_identical() -> None:
    set_determinism(7)
    a = np.random.rand(8)
    set_determinism(7)
    b = np.random.rand(8)
    assert np.allclose(a, b)


def test_reference_run_disables_tf32() -> None:
    report = set_determinism(0)
    assert report["tf32"] is False
    try:
        import torch
    except ImportError:
        return
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
        assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
        assert report.get("bf16_reduced_precision_reduction") is False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
        assert torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is False
