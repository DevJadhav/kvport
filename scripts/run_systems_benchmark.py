#!/usr/bin/env python3
"""Latency + memory clean-room for the incremental handoff.

Superseded for reporting by ``run_handoff_eval.py handoff``: the 2048-token speedup printed here
is extrapolated from about 1022 tokens.

Requires a SIGNED frozen_candidate.json. systems_shard x2 (H100) -> systems_finalize.

    python scripts/run_systems_benchmark.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "modal"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_cross_family import _join, _spawn  # noqa: E402

MANIFESTS = ROOT / "artifacts" / "manifests"
SYSTEMS_SHARDS = 2


def main() -> int:
    from modal import Function

    from kvport.cloud.frozen_eval import verify_frozen_candidate

    reg = verify_frozen_candidate(check_volume=False)
    print(f"frozen candidate {reg['candidate_sha'][:12]} verified")

    ids = _spawn("systems_shard", SYSTEMS_SHARDS)
    (MANIFESTS / "systems_shard_calls.json").write_text(
        json.dumps({"call_ids": ids}, indent=2) + "\n"
    )
    parts = _join(ids)
    (MANIFESTS / "systems_shard_parts.json").write_text(
        json.dumps(parts, indent=2, default=str) + "\n"
    )

    out = Function.from_name("kvport", "systems_finalize").remote(parts)
    if out.get("report_md"):
        (ROOT / "artifacts/reports/systems.md").write_text(out["report_md"])
    (MANIFESTS / "systems.json").write_text(
        json.dumps({k: v for k, v in out.items() if k != "report_md"}, indent=2, default=str) + "\n"
    )
    print(json.dumps({k: v for k, v in out.items() if k != "directions"}, indent=2))
    return 0 if out.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
