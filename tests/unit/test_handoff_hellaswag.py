"""handoff-eval HellaSwag: preprocessing and acc_norm arithmetic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kvport.cloud.handoff_eval import _hs_clean, run_handoff_hellaswag_finalize

pytestmark = pytest.mark.cpu


def test_hs_clean_matches_lm_eval_preprocessing() -> None:
    assert _hs_clean(" A man [title] sits  down ") == "A man. sits down"
    assert _hs_clean("He [laughs] waves.") == "He waves."


def _row(i: int, gold: int, native: int, kvport: int, cold: int) -> dict[str, Any]:
    def ll(pick: int) -> list[float]:
        return [-1.0 if j == pick else -9.0 for j in range(4)]

    return {
        "index": i,
        "gold": gold,
        "n_ctx": 30,
        "lens": [3, 3, 3, 3],
        "ll": {"native": ll(native), "kvport": ll(kvport), "cold": ll(cold)},
    }


def test_acc_norm_retention_and_agreement(tmp_path: Path) -> None:
    (tmp_path / "artifacts/manifests").mkdir(parents=True)
    rows = (
        [_row(i, 0, 0, 0, 1) for i in range(6)]  # native and kvport right, cold wrong
        + [_row(6 + i, 0, 0, 1, 0) for i in range(2)]  # kvport wrong
        + [_row(8 + i, 0, 2, 2, 2) for i in range(2)]  # all wrong, all agree
    )
    parts = [{"elapsed_s": 1.0, "directions": {"d": {"rows": rows, "n": 10, "n_skipped": 1}}}]
    e = run_handoff_hellaswag_finalize(parts, repo=tmp_path, out_name="handoff_hellaswag_t")[
        "directions"
    ]["d"]
    assert e["acc_norm_native"] == pytest.approx(0.8)
    assert e["acc_norm_kvport"] == pytest.approx(0.6)
    assert e["acc_norm_cold"] == pytest.approx(0.2)
    assert e["retention_kvport"] == pytest.approx(0.75)
    assert e["recovery_kvport"] == pytest.approx((0.6 - 0.2) / (0.8 - 0.2))
    assert e["delta_kvport_minus_native"] == pytest.approx(-0.2)
    assert e["agree_with_native_kvport"] == pytest.approx(0.8)
    assert (tmp_path / "artifacts/manifests/handoff_hellaswag_t.json").exists()


def test_length_normalisation_changes_the_choice(tmp_path: Path) -> None:
    (tmp_path / "artifacts/manifests").mkdir(parents=True)
    # ending 0: LL -4 over 1 token (-4.0/token); ending 1: LL -6 over 3 tokens (-2.0/token)
    row = {
        "index": 0,
        "gold": 1,
        "n_ctx": 30,
        "lens": [1, 3, 3, 3],
        "ll": {a: [-4.0, -6.0, -30.0, -30.0] for a in ("native", "kvport", "cold")},
    }
    parts = [{"directions": {"d": {"rows": [row, row], "n": 2, "n_skipped": 0}}}]
    e = run_handoff_hellaswag_finalize(parts, repo=tmp_path, out_name="handoff_hellaswag_t")[
        "directions"
    ]["d"]
    assert e["acc_norm_native"] == 1.0
