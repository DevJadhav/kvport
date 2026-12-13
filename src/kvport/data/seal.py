"""Trainer cannot mount test/; sealed namespaces refuse writes. CPU only."""

from __future__ import annotations

from pathlib import Path


class SealError(RuntimeError):
    pass


SEAL_MARKER = "SEALED"


def is_sealed(prefix: Path) -> bool:
    return (Path(prefix) / SEAL_MARKER).exists()


def seal_prefix(prefix: Path) -> Path:
    """Mark a feature prefix read-only. Does not chmod live capture volumes."""
    prefix = Path(prefix)
    prefix.mkdir(parents=True, exist_ok=True)
    marker = prefix / SEAL_MARKER
    marker.write_text("readonly\n")
    return marker


def refuse_if_sealed(prefix: Path) -> None:
    if is_sealed(prefix):
        raise SealError(f"post-seal write refused: {prefix}")


def write_under(prefix: Path, name: str, data: str) -> Path:
    refuse_if_sealed(prefix)
    dest = Path(prefix) / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(data)
    return dest


class MountError(RuntimeError):
    pass


def trainer_open_prefix(root: Path, prefix: str) -> Path:
    """Trainer mount. ``test/`` is evaluator-only.

    Presence of ``test/`` on disk is allowed; only mounting it is refused.
    """
    if prefix == "test":
        raise MountError("trainer cannot mount test prefix")
    return Path(root) / prefix


def listed_trainer_prefixes(root: Path) -> list[str]:
    root = Path(root)
    if not root.exists():
        return []
    names: list[str] = []
    for p in sorted(root.iterdir()):
        if p.is_dir() and p.name != "test":
            names.append(p.name)
    return names
