"""Prompt eligibility with typed exclusion reasons. No silent drops.

Default floor is 1024 target content tokens. Tests that need a
toy-length prompt must pass min_content_tokens explicitly.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

DEFAULT_MIN_CONTENT_TOKENS = 1024


@dataclass(frozen=True)
class Eligibility:
    ok: bool
    reason: str | None
    n_target_content_tokens: int
    n_bytes: int


def check_prompt(
    text: str,
    n_target_content_tokens: int,
    *,
    min_content_tokens: int = DEFAULT_MIN_CONTENT_TOKENS,
    require_bootstrap: bool = True,
) -> Eligibility:
    try:
        raw = text.encode("utf-8")
        raw.decode("utf-8")
    except UnicodeError:
        return Eligibility(False, "invalid_utf8", n_target_content_tokens, 0)
    if n_target_content_tokens < min_content_tokens:
        return Eligibility(False, "too_short", n_target_content_tokens, len(raw))
    if require_bootstrap and n_target_content_tokens < 2:
        return Eligibility(False, "no_bootstrap_token", n_target_content_tokens, len(raw))
    return Eligibility(True, None, n_target_content_tokens, len(raw))


def cohort_flow(rows: list[Eligibility]) -> dict[str, int]:
    """Counts eligible vs each typed exclusion reason. No silent drops."""
    counts: Counter[str] = Counter()
    for row in rows:
        if row.ok:
            counts["eligible"] += 1
        else:
            counts[row.reason or "unknown"] += 1
    return dict(counts)


def cohort_table_markdown(flow: dict[str, int]) -> str:
    lines = ["| cohort | n |", "| --- | --- |"]
    for key in sorted(flow):
        lines.append(f"| {key} | {flow[key]} |")
    return "\n".join(lines) + "\n"
