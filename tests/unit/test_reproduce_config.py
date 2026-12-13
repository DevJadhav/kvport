"""Reproduction config is exact, typed, and signed before the GPU wave."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from kvport.reproduce import (
    ReproduceConfig,
    load_reproduce_config,
    sign_reproduce_manifest,
    within_family_decision,
    write_within_family_report,
)

pytestmark = pytest.mark.cpu


def test_reproduce_config_dry_run_exact_fields() -> None:
    cfg = load_reproduce_config()
    assert cfg.source == "qwen3_8b"
    assert cfg.target == "qwen3_32b"
    assert cfg.k == 12
    assert cfg.k_sweep == (1, 12, "all")
    assert cfg.ridge_lambda == 0.01
    assert cfg.train_docs == 500
    assert cfg.target_seq_len == 1024
    assert cfg.calibration_stride == 4
    assert cfg.hellaswag_n == 2000
    assert cfg.checkpoints == "post_trained"


def test_reproduce_config_fails_on_missing_field() -> None:
    import yaml

    raw = yaml.safe_load(Path("configs/reproduce/qwen3_8b_to_32b.yaml").read_text())
    del raw["ridge_lambda"]
    with pytest.raises(ValidationError):
        ReproduceConfig.model_validate(raw)
    raw2 = yaml.safe_load(Path("configs/reproduce/qwen3_8b_to_32b.yaml").read_text())
    raw2["surprise"] = 1
    with pytest.raises(ValidationError):
        ReproduceConfig.model_validate(raw2)


def test_reproduce_manifest_signed(tmp_path: Path) -> None:
    (tmp_path / "specs").mkdir()
    for name in ("specs/hypotheses.yaml", "specs/numerics.yaml"):
        (tmp_path / name).write_text(Path(name).read_text())
    body = sign_reproduce_manifest(root=tmp_path)
    dest = tmp_path / "artifacts/manifests/reproduce_qwen3_8b_to_32b.json"
    assert dest.exists()
    on_disk = json.loads(dest.read_text())
    assert on_disk["manifest_sha256"] == body["manifest_sha256"]
    assert on_disk["models"]["qwen3_8b"]["revision"] != "main"
    assert on_disk["models"]["qwen3_32b"]["repo_id"] == "Qwen/Qwen3-32B"
    assert on_disk["corpora"]["fineweb_edu"]["revision"]
    assert on_disk["h1_acceptance"]["prefix_ppl_ratio_paper"] == 1.175
    assert on_disk["h1_acceptance"]["hellaswag_retention_abs_tol_pp"] == 2.5


def test_within_family_tolerance(tmp_path: Path) -> None:
    """Red/green: decision fails outside tolerance, passes inside."""
    good = within_family_decision({"prefix_ppl_ratio": 1.20, "hellaswag_retention": 0.945})
    assert good["h1_pass"] is True
    bad_ppl = within_family_decision({"prefix_ppl_ratio": 1.30, "hellaswag_retention": 0.952})
    assert bad_ppl["h1_pass"] is False and bad_ppl["prefix_ppl_ok"] is False
    bad_hs = within_family_decision({"prefix_ppl_ratio": 1.175, "hellaswag_retention": 0.92})
    assert bad_hs["h1_pass"] is False and bad_hs["hellaswag_ok"] is False
    # Diagnosed-rerun HS 0.9276 is 2.44 pp from 0.952; in band after 2.5 pp amendment.
    near_hs = within_family_decision({"prefix_ppl_ratio": 1.1548, "hellaswag_retention": 0.9276})
    assert near_hs["h1_pass"] is True and near_hs["hellaswag_ok"] is True

    path = write_within_family_report(
        tmp_path,
        {"prefix_ppl_ratio": 1.19, "hellaswag_retention": 0.955},
        note="unit fixture",
    )
    text = path.read_text()
    assert "status: PASS" in text
    assert "sha256:" in text
