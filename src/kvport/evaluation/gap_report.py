"""Signed cold/native gap report. Decision is mechanical (never hand-set)."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kvport.evaluation.gates import gap_is_positive


def render_gap_report(*, mean_kl: float, ci_low: float, ci_high: float, note: str = "") -> str:
    ok = gap_is_positive(mean_kl=mean_kl, ci_low=ci_low)
    lines = [
        "# Floor-ceiling KL gap",
        "",
        f"status: {'PASS' if ok else 'FAIL'}",
        f"signed_at: {datetime.now(UTC).isoformat()}",
        "",
        f"mean_kl: {mean_kl:.6g}",
        f"ci_low: {ci_low:.6g}",
        f"ci_high: {ci_high:.6g}",
        f"gap_is_positive: {ok}",
        "",
    ]
    if note:
        lines.extend([note, ""])
    body = "\n".join(lines)
    return body + f"sha256: {hashlib.sha256(body.encode()).hexdigest()}\n"


def write_gap_report(path: Path, **kwargs: Any) -> str:
    text = render_gap_report(**kwargs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text
