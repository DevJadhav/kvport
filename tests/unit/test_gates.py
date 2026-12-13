from __future__ import annotations

import pytest

from kvport.evaluation.gates import (
    DirectionResult,
    gap_is_positive,
    mlp_decision,
    transfer_decision,
)

pytestmark = pytest.mark.cpu


def test_gap_is_positive() -> None:
    assert gap_is_positive(mean_kl=2.1, ci_low=0.3) is True
    assert gap_is_positive(mean_kl=2.1, ci_low=0.0) is False


def test_transfer_rule_applied() -> None:
    both = transfer_decision(
        [
            DirectionResult("q2l", 0.1, 0.4),
            DirectionResult("l2q", 0.05, 0.3),
        ]
    )
    assert both["shape"] == "positive" and both["hand_set"] == "false"
    none = transfer_decision([DirectionResult("q2l", -0.1, 0.0), DirectionResult("l2q", -0.2, 0.0)])
    assert none["next"] == "diagnose"


def test_mlp_rule_applied() -> None:
    assert mlp_decision(mlp_better=True, mlp_significant=True, ppl_regression=0.01) == "freeze_mlp"
    assert mlp_decision(mlp_better=True, mlp_significant=False, ppl_regression=0.01).startswith(
        "freeze_ridge"
    )
    assert mlp_decision(mlp_better=False, mlp_significant=True, ppl_regression=0.0).startswith(
        "freeze_ridge"
    )
