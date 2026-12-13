from __future__ import annotations

import torch

from kvport.model_io.base import decode_step_kwargs

pytestmark = __import__("pytest").mark.cpu


def test_decode_step_kwargs_uses_prefix_length() -> None:
    kw = decode_step_kwargs(7, torch.device("cpu"))
    assert kw["position_ids"].tolist() == [[7]]
    assert kw["cache_position"].tolist() == [7]
    assert kw["attention_mask"].shape[-1] == 8
    assert int(kw["attention_mask"].sum()) == 8


def test_bootstrap_omits_attention_mask_from_forward() -> None:
    """Helper still builds a mask; HuggingFaceAdapter.bootstrap must not pass it."""
    import inspect

    from kvport.model_io.base import HuggingFaceAdapter

    src = inspect.getsource(HuggingFaceAdapter.bootstrap)
    assert 'kwargs.pop("attention_mask"' in src
    assert "position_ids" in src or "decode_step_kwargs" in src


def test_last_logit_kwargs_is_safe_without_hf_forward() -> None:
    from kvport.model_io.base import last_logit_kwargs

    kw = last_logit_kwargs()
    assert set(kw) <= {"logits_to_keep", "num_logits_to_keep"}
    if kw:
        assert 1 in kw.values()

    from kvport.model_io.base import forward_last_logit

    class _M:
        def __call__(self, *args, **kwargs):
            if "logits_to_keep" not in kwargs and "num_logits_to_keep" not in kwargs:
                raise TypeError("need last logit kwarg")
            return kwargs

    out = forward_last_logit(_M())
    assert out.get("logits_to_keep") == 1 or out.get("num_logits_to_keep") == 1


def test_eager_sdpa_parity_is_fp32_math_kernel() -> None:
    """Bound lives under numerics.fp32; bf16 vs that bound was a false fail."""
    import inspect

    from kvport.cloud.injection_oracle import _eager_sdpa_kl

    src = inspect.getsource(_eager_sdpa_kl)
    assert "torch.float32" in src
    assert "bfloat16" not in src
    assert "backend_parity_kl" in src
    assert "_math_sdpa" in src
