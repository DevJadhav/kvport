"""Wire empty-row policy into gather. Callers must not skip this for cross-family maps."""

from __future__ import annotations

from torch import Tensor

from kvport.transport.gather import gather_kv
from kvport.transport.policy import PolicyError, SplicePlan, apply_empty_row_policy
from kvport.types import SparseOperator


def apply_transport(
    keys: Tensor,
    values: Tensor,
    op: SparseOperator,
    *,
    target_adds_bos: bool,
    source_adds_bos: bool,
    target_special_mask: Tensor,
) -> tuple[Tensor, Tensor, SplicePlan]:
    """Gather K (argmax) and V (weighted if overlap) after the empty-row policy.

    Raises PolicyError("NO_SOURCE") if a content target row has no source coverage
    and cannot be filled from a source BOS.
    """
    op, plan = apply_empty_row_policy(
        op,
        target_adds_bos=target_adds_bos,
        source_adds_bos=source_adds_bos,
        target_special_mask=target_special_mask,
    )
    mask = target_special_mask.reshape(-1)
    for j in plan.no_source.tolist():
        if 0 <= j < mask.numel() and not bool(mask[j]):
            raise PolicyError("NO_SOURCE")
    k_out, v_out = gather_kv(keys, values, op)
    return k_out, v_out, plan
