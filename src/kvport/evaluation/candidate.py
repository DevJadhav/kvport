"""Signed candidate registry is immutable. UNSIGNED placeholder is not a freeze."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class CandidateError(RuntimeError):
    pass


def load_registry(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def write_registry(path: Path, doc: dict[str, Any]) -> None:
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("status") == "SIGNED":
            raise CandidateError("refuse rewrite of SIGNED registry")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
