"""Signed layer-band residual-MLP vs ridge report. Adoption is decided per direction."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

WILCOXON_ALPHA = 0.025  # Bonferroni over two trained directions
MAX_REG = 0.02


def direction_adopt(
    d: dict[str, Any], *, alpha: float = WILCOXON_ALPHA, max_reg: float = MAX_REG
) -> bool:
    """Adopt MLP for one direction iff every M0-frozen criterion holds."""
    if int(d.get("n_mlp") or 0) <= 0:
        return False
    if float(d.get("mlp_recovery", float("-inf"))) <= float(d.get("ridge_recovery", 0.0)):
        return False
    p = d.get("wilcoxon_p")
    if p is None or float(p) >= alpha:
        return False
    if float(d.get("ppl_regression", 0.0)) > max_reg:
        return False
    if d.get("native_ok") is False:
        return False
    audit_sign = d.get("audit_sign")
    dev_sign = d.get("dev_sign")
    if audit_sign in ("+", "-") and dev_sign in ("+", "-") and audit_sign != dev_sign:
        return False
    return True


def render_mlp_band_report(
    *, per_direction: list[dict[str, Any]], note: str = "", alpha: float = WILCOXON_ALPHA
) -> str:
    decisions: dict[str, str] = {}
    for d in per_direction:
        name = str(d["direction"])
        decisions[name] = "freeze_mlp" if direction_adopt(d, alpha=alpha) else "freeze_ridge"
    any_mlp = any(v == "freeze_mlp" for v in decisions.values())
    all_ridge = all(v == "freeze_ridge" for v in decisions.values())
    status = "FAIL" if all_ridge else ("PASS" if any_mlp else "FAIL")
    overall = "freeze_mlp_per_direction" if any_mlp else "freeze_ridge_no_nonlinear_improvement"
    lines = [
        "# Residual MLP vs ridge (receiver layers 8-15)",
        "",
        f"status: {status}",
        f"signed_at: {datetime.now(UTC).isoformat()}",
        "",
        f"decision: {overall}",
        f"wilcoxon_alpha_bonferroni: {alpha}",
        "hand_set: false",
        "remount_test: false",
        "",
    ]
    for d in per_direction:
        name = str(d["direction"])
        lines.append(
            f"- {name}: adopt={decisions[name]} n_mlp={d.get('n_mlp', 0)} "
            f"ridge_recovery={d['ridge_recovery']:.4g} "
            f"mlp_recovery={d.get('mlp_recovery', float('nan')):.4g} "
            f"wilcoxon_p={d.get('wilcoxon_p')} "
            f"ppl_regression={d.get('ppl_regression', 0.0):.4g} "
            f"native_ok={d.get('native_ok')} "
            f"audit_sign={d.get('audit_sign')} dev_sign={d.get('dev_sign')}"
        )
    lines.append("")
    if note:
        lines.extend([note, ""])
    lines.append(
        "Per-direction freeze. Do not rewrite mlp_decision.md or frozen_candidate.json. "
        "Dev split only; the sealed test split is not mounted."
    )
    lines.append("")
    body = "\n".join(lines)
    return body + f"sha256: {hashlib.sha256(body.encode()).hexdigest()}\n"


def write_mlp_band_report(path: Path, **kwargs: Any) -> str:
    text = render_mlp_band_report(**kwargs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text
