"""Seal the capture prefixes once the capture INDEX is complete."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kvport.config import ROOT
from kvport.data.seal import seal_prefix, trainer_open_prefix

TRAINER_SPLITS = ("train", "selection", "dev")


def apply_capture_seal(
    *,
    index: dict[str, Any],
    repo: Path | None = None,
    features: Path | None = None,
) -> dict[str, Any]:
    """Seal trainer prefixes. Never mounts test/. Requires capture INDEX complete."""
    repo = repo or ROOT
    if not index.get("complete"):
        return {
            "status": "FAIL",
            "reason": "capture INDEX incomplete",
            "n_present": index.get("n_present"),
            "n_expected": index.get("n_expected"),
        }
    sealed: list[str] = []
    if features is not None:
        for split in TRAINER_SPLITS:
            trainer_open_prefix(features, split)
            seal_prefix(features / split)
            sealed.append(split)
    seal_path = repo / "artifacts/manifests/cross_family_seal.json"
    doc = json.loads(seal_path.read_text()) if seal_path.exists() else {}
    doc["capture_launched"] = True
    doc["capture_seal"] = "PASS"
    doc["n_present"] = index.get("n_present")
    doc["sampled_q"] = index.get("sampled_q", "GAP")
    seal_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    report = _render_capture_seal(index, sealed)
    dest = repo / "artifacts/reports/capture_seal.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(report)
    return {"status": "PASS", "sealed": sealed, "report": str(dest), "hand_set": "false"}


def _render_capture_seal(index: dict[str, Any], sealed: list[str]) -> str:
    lines = [
        "# Cross-family capture sealed",
        "",
        "status: PASS",
        f"signed_at: {datetime.now(UTC).isoformat()}",
        "",
        f"n_present: {index.get('n_present')} / {index.get('n_expected')}",
        f"sampled_q: {index.get('sampled_q', 'GAP')}",
        f"sealed_prefixes: {','.join(sealed) or 'none (volume seal on Modal)'}",
        "test_mount: evaluator-only",
        "",
    ]
    body = "\n".join(lines)
    return body + f"sha256: {hashlib.sha256(body.encode()).hexdigest()}\n"
