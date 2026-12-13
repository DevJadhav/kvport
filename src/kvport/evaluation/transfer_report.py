"""Signed transfer decision report. Shape/next come only from transfer_decision()."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from kvport.evaluation.gates import DirectionResult, transfer_decision


def render_transfer_report(*, results: list[DirectionResult], note: str = "") -> str:
    decision = transfer_decision(results)
    if decision["shape"] == "positive":
        status = "PASS"
    elif decision["shape"] == "asymmetric":
        status = "ASYMMETRIC"
    else:
        status = "FAIL"
    lines = [
        "# Ridge vs floor",
        "",
        f"status: {status}",
        f"signed_at: {datetime.now(UTC).isoformat()}",
        "",
        f"shape: {decision['shape']}",
        f"next: {decision['next']}",
        f"wins: {decision['wins']}",
        "hand_set: false",
        "",
    ]
    for row in results:
        lines.append(
            f"- {row.direction}: kl_reduction_ci_low={row.kl_reduction_ci_low:.6g} "
            f"recovery={row.recovery:.6g}"
        )
    lines.append("")
    if note:
        lines.extend([note, ""])
    if decision["next"] == "diagnose":
        lines.append("Run the layer-band diagnosis before any further fit.")
        lines.append("")
    else:
        lines.append("The ridge may be frozen. This report launches nothing.")
        lines.append("")
    body = "\n".join(lines)
    return body + f"sha256: {hashlib.sha256(body.encode()).hexdigest()}\n"


def write_transfer_report(path: Path, *, results: list[DirectionResult], note: str = "") -> str:
    text = render_transfer_report(results=results, note=note)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text
