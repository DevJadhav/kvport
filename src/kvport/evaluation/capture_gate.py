"""Gate the cross-family capture on a passing within-family reproduction.

Does not launch capture, does not acquire a second GPU lease, and does not
fall back to hypotheses.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kvport.config import ROOT
from kvport.evaluation.gates import read_report_status

WITHIN_FAMILY_REPORT = Path("artifacts/reports/within_family.md")
WITHIN_FAMILY_REPORT_VOLUME = Path("/vol/features/within_family.md")


def within_family_report_candidates(root: Path) -> list[Path]:
    """The signed report may live in the repo image or on the features volume."""
    return [
        Path(root) / WITHIN_FAMILY_REPORT,
        Path("/opt/kvport") / WITHIN_FAMILY_REPORT,
        WITHIN_FAMILY_REPORT_VOLUME,
    ]


def within_family_report_status(root: Path) -> str | None:
    found: list[str] = []
    for path in within_family_report_candidates(root):
        status = read_report_status(path)
        if status == "PASS":
            return "PASS"
        if status:
            found.append(status)
    return found[0] if found else None


def within_family_passed(root: Path) -> bool:
    """True only when the signed within-family report says PASS. No YAML fallback."""
    return within_family_report_status(root) == "PASS"


def capture_may_launch(root: Path | None = None) -> dict[str, Any]:
    root = root or ROOT
    status = within_family_report_status(root)
    if status == "PASS":
        return {
            "blocked": False,
            "launched": False,
            "wave": "capture",
            "gate": "capture_seal",
            "reason": (
                "within-family PASS; capture may acquire the capture lease only after the "
                "within-family lease is released. This CPU gate does not launch GPUs."
            ),
        }
    if status in {"FAIL", "BLOCKED"}:
        reason = (
            f"within-family {status}; capture BLOCKED. Cross-family conclusions suspended; "
            "do not start the 10-GPU capture."
        )
    else:
        reason = (
            "within-family reproduction not PASS (report missing or unverified); capture forbidden "
            "until it passes. Cross-family success or failure is uninterpretable."
        )
    return {
        "blocked": True,
        "launched": False,
        "wave": "capture",
        "gate": "capture_seal",
        "within_family_status": status,
        "reason": reason,
    }


def request_capture(root: Path | None = None) -> dict[str, Any]:
    """Refuse capture unless within-family PASS. Never launches a GPU stage itself."""
    decision = capture_may_launch(root)
    if decision["blocked"]:
        return decision
    decision = dict(decision)
    decision["launched"] = False
    decision["note"] = (
        "capture not started; the GPU lease belongs to the within-family stage until it closes."
    )
    return decision
