from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from kvport.evaluation.runner import evaluate_cell, row_schema_fields, write_rows

pytestmark = pytest.mark.cpu


def test_cell_runner_row_schema(tmp_path: Path) -> None:
    fields = row_schema_fields()
    for name in ("mean_kl", "mapper_sha", "split_hash", "kl_ci_low", "prefix_ppl", "recovery"):
        assert name in fields
    native = torch.zeros(4, 5)
    native[:, 0] = 5.0
    cand = native.clone()
    floor = torch.zeros(4, 5)
    floor[:, 1] = 5.0
    rows = evaluate_cell(
        cell_id="toy",
        split="dev",
        logits_native=native,
        logits_by_condition={"floor": floor, "ceiling": native, "candidate": cand},
        ll_by_condition={
            "floor": np.array([-10.0, -8.0]),
            "ceiling": np.array([-2.0, -2.0]),
            "candidate": np.array([-3.0, -3.0]),
        },
        mapper_sha="abc",
        split_hash="def",
        manifest="{}",
    )
    assert {r.condition for r in rows} == {"floor", "ceiling", "candidate"}
    cand_row = next(r for r in rows if r.condition == "candidate")
    assert cand_row.recovery is not None
    write_rows(tmp_path / "cell.parquet", rows)
    assert (tmp_path / "cell.parquet").exists()
