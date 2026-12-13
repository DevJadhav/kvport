"""Frozen Qwen3-8B -> 32B reproduction config, signed before any GPU stage."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from kvport.config import CONFIGS, ROOT, FrozenModel, load_model_config, load_yaml

PAPER_PREFIX_PPL_RATIO = 1.175
PAPER_PPL_REL_TOL = 0.05
PAPER_HELLASWAG_RETENTION = 0.952
PAPER_HELLASWAG_ABS_TOL_PP = 2.5


class ReproduceConfig(FrozenModel):
    source: Literal["qwen3_8b"]
    target: Literal["qwen3_32b"]
    k: int = Field(ge=1)
    k_sweep: tuple[int | Literal["all"], ...]
    ridge_lambda: float = Field(gt=0.0)
    transport: Literal["endpoint"]
    rope_policy: Literal["strip_apply"]
    train_docs: int = Field(ge=1)
    target_seq_len: int = Field(ge=1)
    calibration_stride: int = Field(ge=1)
    hellaswag_n: int = Field(ge=1)
    checkpoints: Literal["post_trained"]


def load_reproduce_config(name: str = "qwen3_8b_to_32b") -> ReproduceConfig:
    """Dry run: any missing or unexpected field raises (extra=forbid, no defaults)."""
    return ReproduceConfig.model_validate(load_yaml(CONFIGS / "reproduce" / f"{name}.yaml"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sign_reproduce_manifest(root: Path | None = None) -> dict[str, Any]:
    """Freeze config + corpus + model pins into a signed manifest (before the run)."""
    root = root or ROOT
    cfg = load_reproduce_config()
    src = load_model_config(cfg.source)
    tgt = load_model_config(cfg.target)
    fineweb = load_yaml(CONFIGS / "data" / "fineweb_edu.yaml")
    wikitext = load_yaml(CONFIGS / "data" / "wikitext2.yaml")
    hellaswag = load_yaml(CONFIGS / "data" / "hellaswag.yaml")
    body: dict[str, Any] = {
        "config": cfg.model_dump(),
        "config_sha256": _sha256_file(CONFIGS / "reproduce" / "qwen3_8b_to_32b.yaml"),
        "models": {
            cfg.source: {"repo_id": src.repo_id, "revision": src.revision},
            cfg.target: {"repo_id": tgt.repo_id, "revision": tgt.revision},
        },
        "corpora": {
            "fineweb_edu": {"repo_id": fineweb["repo_id"], "revision": fineweb["revision"]},
            "wikitext2": {"repo_id": wikitext["repo_id"], "revision": wikitext["revision"]},
            "hellaswag": {"repo_id": hellaswag["repo_id"], "revision": hellaswag["revision"]},
        },
        "h1_acceptance": {
            "prefix_ppl_ratio_paper": PAPER_PREFIX_PPL_RATIO,
            "prefix_ppl_ratio_rel_tol": PAPER_PPL_REL_TOL,
            "hellaswag_retention_paper": PAPER_HELLASWAG_RETENTION,
            "hellaswag_retention_abs_tol_pp": PAPER_HELLASWAG_ABS_TOL_PP,
        },
        "hypotheses_sha256": _sha256_file(root / "specs/hypotheses.yaml"),
        "numerics_sha256": _sha256_file(root / "specs/numerics.yaml"),
    }
    payload = json.dumps(body, indent=2, sort_keys=True)
    body["manifest_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    dest = root / "artifacts/manifests/reproduce_qwen3_8b_to_32b.json"
    text = json.dumps(body, indent=2, sort_keys=True) + "\n"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
    except OSError:
        pass
    return body


def within_family_decision(measured: dict[str, Any]) -> dict[str, Any]:
    """Acceptance: PPL ratio within 5% rel of 1.175; HS retention within 2.5 pp."""
    ratio = float(measured["prefix_ppl_ratio"])
    retention = float(measured["hellaswag_retention"])
    ratio_rel_err = abs(ratio - PAPER_PREFIX_PPL_RATIO) / PAPER_PREFIX_PPL_RATIO
    retention_err_pp = abs(retention - PAPER_HELLASWAG_RETENTION) * 100.0
    ppl_ok = ratio_rel_err <= PAPER_PPL_REL_TOL
    hs_ok = retention_err_pp <= PAPER_HELLASWAG_ABS_TOL_PP
    return {
        "prefix_ppl_ratio": ratio,
        "prefix_ppl_ratio_rel_err": ratio_rel_err,
        "prefix_ppl_ok": bool(ppl_ok),
        "hellaswag_retention": retention,
        "hellaswag_retention_err_pp": retention_err_pp,
        "hellaswag_ok": bool(hs_ok),
        "h1_pass": bool(ppl_ok and hs_ok),
    }


def write_within_family_report(root: Path, measured: dict[str, Any], *, note: str = "") -> Path:
    from datetime import UTC, datetime

    decision = within_family_decision(measured)
    status = "PASS" if decision["h1_pass"] else "FAIL"
    lines = [
        "# Within-family reproduction",
        "",
        f"status: {status}",
        f"signed_at: {datetime.now(UTC).isoformat()}",
        "",
        note,
        "",
        "| metric | paper | reproduced | tolerance | ok |",
        "| --- | --- | --- | --- | --- |",
        (
            f"| prefix-PPL ratio | {PAPER_PREFIX_PPL_RATIO} | "
            f"{decision['prefix_ppl_ratio']:.4f} | rel {PAPER_PPL_REL_TOL} "
            f"(err {decision['prefix_ppl_ratio_rel_err']:.4f}) | {decision['prefix_ppl_ok']} |"
        ),
        (
            f"| HellaSwag retention | {PAPER_HELLASWAG_RETENTION} | "
            f"{decision['hellaswag_retention']:.4f} | {PAPER_HELLASWAG_ABS_TOL_PP} pp "
            f"(err {decision['hellaswag_retention_err_pp']:.2f} pp) | {decision['hellaswag_ok']} |"
        ),
        "",
        "extras:",
        "```json",
        json.dumps(
            {k: v for k, v in measured.items() if k not in {"note"}},
            indent=2,
            sort_keys=True,
            default=str,
        ),
        "```",
    ]
    text = "\n".join(lines) + "\n"
    sha = hashlib.sha256(text.encode()).hexdigest()
    text += f"sha256: {sha}\n"
    dest = root / "artifacts/reports/within_family.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)
    return dest
