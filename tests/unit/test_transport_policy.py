from __future__ import annotations

import pytest
import torch

from kvport.transport.apply import apply_transport
from kvport.transport.endpoint import EndpointTransport
from kvport.transport.policy import PolicyError, apply_empty_row_policy
from kvport.types import SparseOperator

pytestmark = pytest.mark.cpu


def _spans(pairs: list[tuple[int, int]]) -> torch.Tensor:
    return torch.tensor(pairs, dtype=torch.int64)


def test_qwen_to_llama_bos_splice() -> None:
    s = _spans([(0, 3), (3, 6)])
    t = _spans([(-1, -1), (0, 3), (3, 6)])
    op = EndpointTransport().build(s, t)
    mask = torch.tensor([True, False, False])
    new_op, plan = apply_empty_row_policy(
        op, target_adds_bos=True, source_adds_bos=False, target_special_mask=mask
    )
    assert 0 not in new_op.empty_rows.tolist()
    assert plan.dropped_source_bos is False
    keys = torch.randn(1, 2, 2)
    values = torch.randn(1, 2, 2)
    _, _, applied = apply_transport(
        keys,
        values,
        op,
        target_adds_bos=True,
        source_adds_bos=False,
        target_special_mask=mask,
    )
    assert applied.target_bos_rows.tolist()[0] == 0


def test_llama_to_qwen_drops_source_bos() -> None:
    s = _spans([(-1, -1), (0, 3), (3, 6)])
    t = _spans([(0, 3), (3, 6)])
    op = EndpointTransport().build(s, t)
    mask = torch.tensor([False, False])
    _, plan = apply_empty_row_policy(
        op, target_adds_bos=False, source_adds_bos=True, target_special_mask=mask
    )
    assert plan.dropped_source_bos is True


def test_no_source_content_row_errors() -> None:
    op = SparseOperator(
        row=torch.tensor([], dtype=torch.int64),
        col=torch.tensor([], dtype=torch.int64),
        weight=torch.tensor([], dtype=torch.float32),
        shape=(1, 1),
        mode="endpoint",
        empty_rows=torch.tensor([0], dtype=torch.int64),
    )
    keys = torch.zeros(1, 1, 2)
    values = torch.zeros(1, 1, 2)
    with pytest.raises(PolicyError, match="NO_SOURCE"):
        apply_transport(
            keys,
            values,
            op,
            target_adds_bos=False,
            source_adds_bos=False,
            target_special_mask=torch.tensor([False]),
        )
