from __future__ import annotations

import pytest

from kvport.data.eligibility import check_prompt

pytestmark = pytest.mark.cpu


def test_eligibility_pure_and_versioned() -> None:
    ok = check_prompt("hello world", n_target_content_tokens=8, min_content_tokens=2)
    assert ok.ok and ok.reason is None
    bad = check_prompt("x", n_target_content_tokens=1, min_content_tokens=2)
    assert not bad.ok and bad.reason == "too_short"


def test_default_min_content_tokens_is_1024() -> None:
    from kvport.data.eligibility import (
        DEFAULT_MIN_CONTENT_TOKENS,
        cohort_flow,
        cohort_table_markdown,
    )

    assert DEFAULT_MIN_CONTENT_TOKENS == 1024
    short = check_prompt("hello world", n_target_content_tokens=8)
    assert not short.ok and short.reason == "too_short"
    long = check_prompt("x" * 4000, n_target_content_tokens=1024)
    assert long.ok
    flow = cohort_flow([short, long])
    assert flow["eligible"] == 1
    assert flow["too_short"] == 1
    md = cohort_table_markdown(flow)
    assert "eligible" in md and "too_short" in md
