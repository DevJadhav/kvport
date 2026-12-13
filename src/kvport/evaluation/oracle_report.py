"""Sign the injection-oracle report. A FAIL blocks later GPU stages."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kvport.evaluation.self_cache import OracleResult


def render_oracle_report(
    *,
    results: dict[str, dict[str, OracleResult]],
    passed: bool,
    note: str = "",
) -> str:
    lines = [
        "# Injection mechanics (self-cache oracle)",
        "",
        f"status: {'PASS' if passed else 'FAIL'}",
        f"signed_at: {datetime.now(UTC).isoformat()}",
        "",
    ]
    if note:
        lines.extend([note, ""])
    for model, kinds in results.items():
        lines.append(f"## {model}")
        for kind, row in kinds.items():
            lines.append(
                f"- {kind}: n={row.n} mean_kl={row.mean_kl:.6g} top1={row.top1_acc:.6g} "
                f"greedy={row.greedy_acc:.6g} max_|dlogit|={row.max_abs_dlogit:.6g}"
            )
        lines.append("")
    body = "\n".join(lines)
    digest = hashlib.sha256(body.encode()).hexdigest()
    return body + f"sha256: {digest}\n"


def write_oracle_report(path: Path, **kwargs: Any) -> str:
    text = render_oracle_report(**kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text
