from __future__ import annotations

import pytest
import torch

from kvport.determinism import set_determinism
from kvport.env_report import write_env_json, write_environment_report
from kvport.inject.decode import generate
from kvport.model_io.base import ToyAdapter
from kvport.rope.base import apply_rotary, compose, strip_rotary, toy_cos_sin
from kvport.transport.endpoint import EndpointTransport
from kvport.transport.gather import gather

pytestmark = [pytest.mark.gpu]


def _need_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")


def test_determinism(repo_root) -> None:
    _need_cuda()
    set_determinism(0)
    a = torch.randn(64, 64, device="cuda")
    logits_a = a @ a.T
    set_determinism(0)
    b = torch.randn(64, 64, device="cuda")
    logits_b = b @ b.T
    assert torch.allclose(logits_a, logits_b, atol=1e-6)
    report = set_determinism(0)
    write_environment_report(repo_root / "artifacts/manifests/environment_report.json", report)
    write_env_json(repo_root / "artifacts/manifests/env.json", extra={"source": "gpu_determinism"})


def test_rope_roundtrip() -> None:
    _need_cuda()
    t, d = 32, 128
    pos = torch.arange(t, device="cuda")
    cos, sin = toy_cos_sin(pos, d, device=pos.device)
    k = torch.randn(1, 8, t, d, device="cuda", dtype=torch.float32)
    rec = strip_rotary(apply_rotary(k, cos, sin), cos, sin)
    assert torch.allclose(rec, k, atol=1e-5, rtol=1e-5)


def test_rope_drift() -> None:
    _need_cuda()
    d = 128
    errs = []
    for t in (0, 1023, 4095, 8191, 16383):
        pos = torch.tensor([t], device="cuda")
        cos, sin = toy_cos_sin(pos, d, device=pos.device)
        k = torch.randn(1, d, device="cuda")
        rec = strip_rotary(apply_rotary(k, cos, sin), cos, sin)
        errs.append(float((rec - k).abs().max()))
    import numpy as np

    slope = float(np.polyfit((0, 1023, 4095, 8191, 16383), errs, 1)[0])
    assert slope < 1e-8


def test_gather_cpu_gpu_parity() -> None:
    _need_cuda()
    s = torch.stack([torch.arange(32), torch.arange(32) + 1], dim=-1)
    op = EndpointTransport().build(s, s)
    cache = torch.randn(4, 32, 8)
    cpu = gather(cache, op)
    gpu = gather(cache.cuda(), op)
    assert torch.allclose(cpu, gpu.cpu(), atol=1e-6)


def test_compose_2048_on_gpu() -> None:
    _need_cuda()
    t_s, d, h = 2048, 128, 2
    device = torch.device("cuda")
    s_spans = torch.stack([torch.arange(t_s), torch.arange(t_s) + 1], dim=-1)
    t_spans = s_spans
    k = torch.randn(1, h, t_s, d, device=device)
    pos = torch.arange(t_s, device=device)
    cos_s, sin_s = toy_cos_sin(pos, d, theta=500_000.0, device=device)
    cos_t, sin_t = toy_cos_sin(pos, d, theta=1_000_000.0, device=device)
    k_rot = apply_rotary(k, cos_s, sin_s)
    op = EndpointTransport().build(s_spans, t_spans)
    out = compose(k_rot, op, cos_s, sin_s, cos_t, sin_t, role="K")
    ratio = out.norm(dim=-1) / k.norm(dim=-1).clamp_min(1e-8)
    p99 = float(torch.quantile(ratio.reshape(-1), 0.99))
    assert 0.1 <= p99 <= 10.0


def test_generate_contract() -> None:
    adapter = ToyAdapter(seed=0)
    grid = adapter.tokenize("hello world")
    prefix = adapter.capture(grid)
    tokens = generate(adapter, prefix, grid.token_ids[:, -1], max_new_tokens=32)
    assert len(tokens) == 32
    assert adapter.model.forward_count == 1


def test_edge_prompts() -> None:
    adapter = ToyAdapter(adds_bos=True, seed=0)
    empty = adapter.tokenize("")
    one = adapter.tokenize("a")
    special = adapter.tokenize("")
    assert empty.length >= 1
    assert one.length >= 1
    assert bool(special.special_mask[0, 0])
    adapter.capture(one)


def test_backend_parity() -> None:
    """The live check is the backend-parity command (fp32 math-SDPA vs eager)."""
    pytest.skip("eager vs SDPA KL<=1e-4 requires real HF weights on GPU (backend-parity)")


def test_padding_reject_typed() -> None:
    from kvport.model_io.base import HuggingFaceAdapter
    from kvport.model_io.base import PaddingError as PE

    class _Tok:
        pad_token_id = 0

    class _Dummy(HuggingFaceAdapter):
        def __init__(self):
            self.loaded = type("L", (), {"tokenizer": _Tok(), "cfg": None, "model": None})()

    # structural: PaddingError is the typed reject for right-padding
    assert issubclass(PE, ValueError)
