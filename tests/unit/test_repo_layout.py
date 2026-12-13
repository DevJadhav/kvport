"""Repository layout"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

REQUIRED = [
    "pyproject.toml",
    "README.md",
    "docs/architecture.md",
    "docs/token_transport.md",
    "docs/mappers.md",
    "docs/evaluation.md",
    "docs/reproducibility.md",
    "CONTRIBUTING.md",
    "paper/main.tex",
    "artifacts/manifests/frozen_candidate.json",
    "specs/hypotheses.yaml",
    "specs/cache_contract.schema.json",
    "specs/cache_abi_v0.1.yaml",
    "specs/numerics.yaml",
    "specs/modal_resources.yaml",
    "src/kvport/cli.py",
    "src/kvport/config.py",
    "src/kvport/provenance.py",
    "src/kvport/determinism.py",
    "src/kvport/transport/utf8.py",
    "src/kvport/mappers/ridge.py",
    "src/kvport/metrics/distribution.py",
    "modal/app.py",
    "modal/controller.py",
    "tests/golden",
    "evals/frozen",
    "release/reproduce.sh",
]


def test_repo_layout_exists(repo_root: Path) -> None:
    missing = [p for p in REQUIRED if not (repo_root / p).exists()]
    assert missing == [], f"missing paths: {missing}"
