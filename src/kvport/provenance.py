"""Content-addressed run manifests. Stale hashes abort before model load."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class ProvenanceError(RuntimeError):
    pass


@dataclass(frozen=True)
class RunManifest:
    code_commit: str
    image_digest: str
    model_revisions: dict[str, str]
    tokenizer_revisions: dict[str, str]
    split_hashes: dict[str, str]
    abi_version: str
    mapper_sha: str
    seed: int
    gpu_type: str
    cuda: str
    cudnn: str
    hypotheses_sha: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2)


REQUIRED_FIELDS = (
    "code_commit",
    "image_digest",
    "model_revisions",
    "tokenizer_revisions",
    "split_hashes",
    "abi_version",
    "mapper_sha",
    "seed",
    "gpu_type",
    "cuda",
    "cudnn",
    "hypotheses_sha",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def validate_manifest(manifest: dict[str, Any], *, expected: dict[str, Any] | None = None) -> None:
    missing = [k for k in REQUIRED_FIELDS if k not in manifest]
    if missing:
        raise ProvenanceError(f"manifest missing fields: {missing}")
    if expected is None:
        return
    for key in ("mapper_sha", "abi_version", "hypotheses_sha"):
        if key in expected and manifest[key] != expected[key]:
            raise ProvenanceError(f"revision mismatch on {key}: {manifest[key]} != {expected[key]}")
    for side in ("model_revisions", "tokenizer_revisions"):
        if side in expected:
            got = manifest[side]
            want = expected[side]
            for name, rev in want.items():
                if got.get(name) != rev:
                    raise ProvenanceError(f"revision mismatch on {side}.{name}")


def assert_not_stale(mapper_sha: str, expected_sha: str) -> None:
    if mapper_sha != expected_sha:
        raise ProvenanceError("stale mapper sha; abort before model load")


def default_manifest(*, image_digest: str = "local", gpu_type: str = "cpu") -> dict[str, Any]:
    """Minimal valid manifest used as the first check in every Modal entrypoint."""
    from kvport.config import ROOT

    geo = json.loads((ROOT / "artifacts/manifests/geometry.json").read_text())
    models = {name: row["revision"] for name, row in geo.items()}
    hyps = ROOT / "specs/hypotheses.yaml"
    return {
        "code_commit": os.environ.get("KVPORT_COMMIT", "local"),
        "image_digest": image_digest,
        "model_revisions": models,
        "tokenizer_revisions": models,
        "split_hashes": {"train": "0" * 64},
        "abi_version": "v0.1",
        "mapper_sha": "0" * 64,
        "seed": 0,
        "gpu_type": gpu_type,
        "cuda": os.environ.get("KVPORT_CUDA", "unknown"),
        "cudnn": os.environ.get("KVPORT_CUDNN", "unknown"),
        "hypotheses_sha": sha256_file(hyps) if hyps.exists() else "0" * 64,
    }
