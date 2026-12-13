from __future__ import annotations

import numpy as np
import pytest

from kvport.evaluation.slices import stratified_means, write_strata_csv

pytestmark = pytest.mark.cpu


def test_stratified_sums_to_total(tmp_path) -> None:
    values = np.concatenate([np.ones(300), np.full(300, 2.0)])
    labels = np.array(["a"] * 300 + ["b"] * 300)
    out = stratified_means(values, labels, min_bucket=100, n_boot=200, seed=0)
    assert out["__all__"]["n"] == 600
    assert int(out["a"]["n"]) + int(out["b"]["n"]) == int(out["__all__"]["n"])
    weighted = (
        float(out["a"]["mean"]) * int(out["a"]["n"]) + float(out["b"]["mean"]) * int(out["b"]["n"])
    ) / 600
    assert weighted == pytest.approx(float(out["__all__"]["mean"]))
    tiny = stratified_means(np.ones(10), np.array(["x"] * 10), min_bucket=500)
    assert tiny["x"]["status"] == "INSUFFICIENT"
    write_strata_csv(tmp_path / "strata_cell.csv", out)
    text = (tmp_path / "strata_cell.csv").read_text()
    assert "ci_low" in text
