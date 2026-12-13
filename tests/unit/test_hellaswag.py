from __future__ import annotations

import pytest

from kvport.evaluation.hellaswag import acc_norm_with_gold, native_matches_lm_eval, score_item

pytestmark = pytest.mark.cpu


def test_hellaswag_gold_not_always_zero() -> None:
    scores, gold = score_item([0.1, 0.9, 0.2, 0.3], [2, 2, 2, 2], gold=1)
    assert acc_norm_with_gold([(scores, gold)]) == 1.0
    wrong = acc_norm_with_gold([([0.9, 0.1, 0.0, 0.0], 1)])
    assert wrong == 0.0


def test_hellaswag_native_matches_lm_eval(numerics) -> None:
    assert native_matches_lm_eval(0.80, 0.804, limit_pp=numerics["hellaswag_native_pp"])
    assert not native_matches_lm_eval(0.80, 0.81, limit_pp=numerics["hellaswag_native_pp"])
