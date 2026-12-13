"""Mechanical gate rules. Decision fields are never hand-set."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPORT_STATUS_MAX_LINES = 12


def read_report_status(path: Path, *, max_lines: int = REPORT_STATUS_MAX_LINES) -> str | None:
    """Scan a signed gate report's leading lines for ``status: <value>``.

    Shared by every gate that reads an ``artifacts/reports/*.md`` file
    so the scan window can't silently drift between them.
    """
    if not path.exists():
        return None
    for line in path.read_text().splitlines()[:max_lines]:
        if line.startswith("status:"):
            return line.split(":", 1)[1].strip()
    return None


@dataclass(frozen=True)
class DirectionResult:
    direction: str
    kl_reduction_ci_low: float
    recovery: float


def gap_is_positive(
    *,
    mean_kl: float,
    ci_low: float,
    min_nats: float = 2.0,
) -> bool:
    """Floor-ceiling KL gap with positive CI. Headline slice must separate."""
    return bool(ci_low > 0.0 and mean_kl >= min_nats)


def transfer_decision(results: list[DirectionResult]) -> dict[str, str]:
    """Both directions win → freeze; one → freeze asymmetric; neither → diagnose."""
    wins = [r.direction for r in results if r.kl_reduction_ci_low > 0]
    if len(wins) == len(results) and results:
        shape = "positive"
        next_phase = "freeze"
    elif len(wins) == 1:
        shape = "asymmetric"
        next_phase = "freeze_asymmetric"
    else:
        shape = "negative"
        next_phase = "diagnose"
    return {
        "shape": shape,
        "next": next_phase,
        "wins": ",".join(wins),
        "hand_set": "false",
    }


def mlp_decision(
    *, mlp_better: bool, mlp_significant: bool, ppl_regression: float, max_reg: float = 0.02
) -> str:
    """Freeze the MLP only if, in every trained direction, it beats the ridge by a
    paired-significant margin (Wilcoxon on per-doc suffix NLL — the spec's primary
    test) without a relative PPL regression above ``max_reg``. A point-estimate
    win alone is not enough; a coin-flip improvement must fall back to the ridge."""
    if mlp_better and mlp_significant and ppl_regression <= max_reg:
        return "freeze_mlp"
    return "freeze_ridge_no_nonlinear_improvement"
