"""Signed residual-MLP vs ridge report. Decision is mechanical (mlp_decision)."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kvport.evaluation.gates import mlp_decision


def render_mlp_report(
    *, per_direction: list[dict[str, Any]], max_reg: float = 0.02, note: str = ""
) -> str:
    # MLP adopted only if it beats ridge in every trained direction by a
    # paired-significant margin (Wilcoxon p < 0.05) and PPL regression < max_reg.
    trained = [d for d in per_direction if d.get("n_mlp", 0) > 0]
    mlp_better = bool(trained) and all(d["mlp_recovery"] > d["ridge_recovery"] for d in trained)
    mlp_significant = bool(trained) and all(d.get("mlp_significant") for d in trained)
    worst_reg = max((d["ppl_regression"] for d in trained), default=0.0)
    decision = mlp_decision(
        mlp_better=mlp_better,
        mlp_significant=mlp_significant,
        ppl_regression=worst_reg,
        max_reg=max_reg,
    )
    status = "PASS" if decision == "freeze_mlp" else "FAIL"
    lines = [
        "# Residual MLP vs ridge",
        "",
        f"status: {status}",
        f"signed_at: {datetime.now(UTC).isoformat()}",
        "",
        f"decision: {decision}",
        f"mlp_better_every_trained_direction: {mlp_better}",
        f"mlp_paired_significant_every_trained_direction: {mlp_significant}",
        f"worst_ppl_regression: {worst_reg:.4g}  (max_reg {max_reg})",
        "hand_set: false",
        "",
    ]
    for d in per_direction:
        lines.append(
            f"- {d['direction']}: n_mlp={d.get('n_mlp', 0)} "
            f"ridge_recovery={d['ridge_recovery']:.4g} "
            f"mlp_recovery={d.get('mlp_recovery', float('nan')):.4g} "
            f"wilcoxon_p={d.get('wilcoxon_p')} "
            f"ppl_regression={d.get('ppl_regression', 0.0):.4g}"
        )
    lines.append("")
    if note:
        lines.extend([note, ""])
    lines.append(
        "freeze_mlp -> sign frozen_candidate.json with MLP for trained directions."
        if decision == "freeze_mlp"
        else "freeze_ridge -> nonlinear did not clear the bar; keep the linear map."
    )
    lines.append("")
    body = "\n".join(lines)
    return body + f"sha256: {hashlib.sha256(body.encode()).hexdigest()}\n"


def write_mlp_report(path: Path, **kwargs: Any) -> str:
    text = render_mlp_report(**kwargs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text
