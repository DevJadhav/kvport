"""Idempotent shard runner: skip if COMPLETE marker and hashes match."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path


def run_shard(
    out_dir: Path,
    job_id: str,
    hashes: dict[str, str],
    fn: Callable[[], None],
) -> bool:
    """Return True if work ran, False if skipped."""
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / "COMPLETE"
    man = out_dir / "manifest.json"
    if marker.exists() and man.exists():
        old = json.loads(man.read_text())
        if old.get("job_id") == job_id and old.get("hashes") == hashes:
            return False
    fn()
    man.write_text(json.dumps({"job_id": job_id, "hashes": hashes}, sort_keys=True, indent=2))
    marker.write_text("ok\n")
    return True
