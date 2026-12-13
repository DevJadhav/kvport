from __future__ import annotations

import os
from pathlib import Path

import pytest

from kvport.envfile import envfile_path, load_envfile

pytestmark = pytest.mark.cpu


def test_envfile_is_gitignored(repo_root: Path) -> None:
    gitignore = (repo_root / ".gitignore").read_text()
    assert ".env" in gitignore
    assert "!.env.example" in gitignore


def test_load_envfile_sets_hf_token_from_repo_env() -> None:
    path = envfile_path()
    if not path.is_file():
        pytest.skip(".env not present")
    load_envfile()
    assert os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    assert os.environ.get("MODAL_TOKEN_ID")
    assert os.environ.get("MODAL_TOKEN_SECRET")
