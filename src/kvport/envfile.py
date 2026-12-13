"""Load repo-root .env into os.environ. Existing process env wins."""

from __future__ import annotations

import os
from pathlib import Path

_LOADED = False


def envfile_path() -> Path:
    root = Path(os.environ.get("KVPORT_ROOT", Path(__file__).resolve().parents[2]))
    return root / ".env"


def load_envfile(*, override: bool = False) -> Path | None:
    """Parse `.env` once. Returns the path if it existed."""
    global _LOADED
    path = envfile_path()
    if not path.is_file():
        _LOADED = True
        return None
    if _LOADED and not override:
        return path
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if override or key not in os.environ:
            os.environ[key] = value
    _LOADED = True
    return path


load_envfile()
