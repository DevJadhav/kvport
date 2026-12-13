"""ABI schema goldens and negatives."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
import torch

from kvport.cache_contract import GOLDEN_INVARIANTS, validate_manifest_dict
from kvport.cache_contract.validate import ABIError, assert_layout_bhtd, load_schema

pytestmark = pytest.mark.cpu


def test_abi_schema_validates_golden(repo_root: Path) -> None:
    golden = json.loads((repo_root / "tests/golden/abi/golden_manifest.json").read_text())
    validate_manifest_dict(golden)
    assert len(GOLDEN_INVARIANTS) == 7


def test_negative_fixtures_fail_schema(repo_root: Path) -> None:
    schema = load_schema()
    neg = repo_root / "tests/golden/abi/negative"
    files = list(neg.glob("*.json"))
    assert len(files) >= 7
    for path in files:
        doc = json.loads(path.read_text())
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(doc, schema)


def test_abi_rejects_bthd_as_bhtd() -> None:
    # [B, T, H, D] mis-labelled as BHTD: T=1024, H=8
    fake = torch.zeros(1, 1024, 8, 128)
    with pytest.raises(ABIError):
        assert_layout_bhtd(fake)
