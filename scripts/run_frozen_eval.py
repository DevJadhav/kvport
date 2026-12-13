#!/usr/bin/env python3
"""One-shot frozen evaluation on the sealed test split. Requires a SIGNED
frozen_candidate.json. Local preflight -> frozen_eval_shard x8 -> frozen_eval_finalize.

    python scripts/run_frozen_eval.py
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
FROZEN_EVAL_SHARDS = 8


def main() -> int:
    from modal import Function

    from kvport.cloud.frozen_eval import verify_frozen_candidate

    # Raises unless the registry is SIGNED and covers both directions; each eval shard
    # re-verifies the bundle hashes on the volume before it mounts the test split.
    reg = verify_frozen_candidate(check_volume=False)
    print(f"frozen candidate {reg['candidate_sha'][:12]} is signed")

    ids = _spawn("frozen_eval_shard", FROZEN_EVAL_SHARDS)
    (MANIFESTS / "frozen_eval_shard_calls.json").write_text(
        json.dumps({"call_ids": ids}, indent=2) + "\n"
    )
    parts = _join(ids)
    (MANIFESTS / "frozen_eval_shard_parts.json").write_text(
        json.dumps(parts, indent=2, default=str) + "\n"
    )

    out = Function.from_name("kvport", "frozen_eval_finalize").remote(parts)
    if out.get("report_md"):
        (ROOT / "artifacts/reports/frozen_eval.md").write_text(out["report_md"])
    (MANIFESTS / "frozen_test_eval.json").write_text(
        json.dumps({k: v for k, v in out.items() if k != "report_md"}, indent=2, default=str) + "\n"
    )
    print(json.dumps({k: v for k, v in out.items() if k != "directions"}, indent=2))
    for d in out.get("directions") or []:
        print(" ", d)
    return 0 if out.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
