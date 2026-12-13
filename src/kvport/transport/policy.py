"""Empty-row policy and per-direction special-token splice plan."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum

import torch
from torch import Tensor

from kvport.types import SparseOperator


class EmptyPolicy(StrEnum):
    SOURCE_BOS = "source_bos"
    NO_SOURCE = "no_source"
    TARGET_BOS_SPLICE = "target_bos_splice"
    DROP_SOURCE_BOS = "drop_source_bos"


@dataclass(frozen=True)
class SplicePlan:
    target_bos_rows: Tensor
    source_bos_fill: Tensor
    no_source: Tensor
    dropped_source_bos: bool


class PolicyError(RuntimeError):
    pass


def apply_empty_row_policy(
    op: SparseOperator,
    *,
    target_adds_bos: bool,
    source_adds_bos: bool,
    target_special_mask: Tensor,
) -> tuple[SparseOperator, SplicePlan]:
    """Fill or label empty rows. Never silently zero a content position."""
    mask = target_special_mask
    if mask.ndim == 2:
        mask = mask[0]
    empty = set(int(x) for x in op.empty_rows.tolist())
    bos_rows = torch.nonzero(mask, as_tuple=False).flatten()
    source_bos_fill: list[int] = []
    no_source: list[int] = []
    remaining_empty: list[int] = []
    for j in empty:
        if target_adds_bos and j == 0 and bool(mask[0]):
            continue  # spliced exactly from receiver BOS cache
        if source_adds_bos:
            source_bos_fill.append(j)
        else:
            no_source.append(j)
            remaining_empty.append(j)
    plan = SplicePlan(
        target_bos_rows=bos_rows,
        source_bos_fill=torch.tensor(source_bos_fill, dtype=torch.int64),
        no_source=torch.tensor(no_source, dtype=torch.int64),
        dropped_source_bos=source_adds_bos and not target_adds_bos,
    )
    new_op = replace(op, empty_rows=torch.tensor(remaining_empty, dtype=torch.int64))
    return new_op, plan
