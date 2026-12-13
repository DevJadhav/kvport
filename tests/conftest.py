from pathlib import Path

import pytest
import yaml

from kvport.envfile import load_envfile

load_envfile()

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def numerics() -> dict:
    return yaml.safe_load((ROOT / "specs" / "numerics.yaml").read_text())
