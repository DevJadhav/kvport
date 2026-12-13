"""handoff-eval finalizers: recovery arithmetic, optional arms, and run-tagged outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from kvport.cloud.handoff_eval import (
    DOC_JOIN,
    WINDOWS,
    handoff_contexts,
    run_handoff_eval_finalize,
    run_handoff_latency_finalize,
    window_means,
)

pytestmark = pytest.mark.cpu

N = 32


def _arm(nll: float, n: int = N, lcp: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "win_nll": window_means(torch.full((n,), nll)),
        "win_top1": window_means(torch.ones(n)),
    }
    if lcp is not None:
        out["lcp"], out["lcp_margin"] = lcp, lcp
    return out


def _row(doc: int, *, kv: float, trunc: float | None, bos: bool) -> dict[str, Any]:
    def tf(with_lcp: bool) -> dict[str, Any]:
        arms = {
            "native": _arm(1.0, lcp=N if with_lcp else None),
            "cold": _arm(5.0, lcp=0 if with_lcp else None),
            "kvport": _arm(kv, lcp=10 if with_lcp else None),
        }
        if trunc is not None:
            arms["kvport_trunc"] = _arm(trunc, lcp=2 if with_lcp else None)
        if bos:
            arms["bos_native"] = _arm(kv - 0.5, lcp=12 if with_lcp else None)
        return arms

    ids = list(range(N))
    return {
        "doc": doc,
        "past": 1022,
        "n_gen": N,
        "n_ref": N,
        "n_source_tokens": 1043,
        "n_source_trunc": 1024,
        "uncovered_trunc": 11 if trunc is not None else 0,
        "tf": {"real": tf(False), "greedy": tf(True)},
        "tok": {},
        "free": {
            "ids": {"native": ids, "kvport": ids[:10] + [-1] * (N - 10), "cold": [-1] * N},
            "ref_ids": ids,
            "first_div": {"kvport": 10, "cold": 0},
        },
    }


def _parts(tag: str = "full") -> list[dict[str, Any]]:
    rows = [_row(600 + i, kv=2.0, trunc=4.0, bos=i % 2 == 0) for i in range(6)]
    return [
        {
            "shard": 0,
            "dataset": "fineweb_dev",
            "run_tag": tag,
            "n_gen": N,
            "complete": True,
            "elapsed_s": 12.0,
            "directions": {"qwen3_8b_base_to_llama31_8b": {"rows": rows, "n": 6, "n_skipped": 0}},
        }
    ]


def _repo(tmp_path: Path) -> Path:
    (tmp_path / "artifacts/manifests").mkdir(parents=True)
    return tmp_path


def test_recovery_is_gap_fraction_per_window(tmp_path: Path) -> None:
    out = run_handoff_eval_finalize(_parts(), repo=_repo(tmp_path))
    d = out["directions"]["qwen3_8b_base_to_llama31_8b"]
    probe = d["real"]["by_window"]["1-1"]
    # (2 - 5) / (1 - 5) = 0.75 and (4 - 5) / (1 - 5) = 0.25
    assert probe["kvport"]["recovery_pooled"] == pytest.approx(0.75)
    assert probe["kvport"]["recovery_mean_of_ratios"] == pytest.approx(0.75)
    assert probe["kvport_trunc"]["recovery_pooled"] == pytest.approx(0.25)
    assert probe["kvport"]["dnll_vs_native"] == pytest.approx(1.0)
    assert probe["kvport"]["frac_docs_worse_than_cold"] == 0.0
    assert probe["nll_native"] == pytest.approx(1.0) and probe["nll_cold"] == pytest.approx(5.0)


def test_stored_arm_is_trunc_where_truncated_else_matched(tmp_path: Path) -> None:
    parts = _parts()
    rows = parts[0]["directions"]["qwen3_8b_base_to_llama31_8b"]["rows"]
    rows[0] = _row(600, kv=2.0, trunc=None, bos=True)  # one fully covered doc
    d = run_handoff_eval_finalize(parts, repo=_repo(tmp_path))["directions"][
        "qwen3_8b_base_to_llama31_8b"
    ]
    probe = d["real"]["by_window"]["1-1"]
    assert probe["kvport_trunc"]["n"] == 5 and probe["kvport_stored"]["n"] == 6
    # five docs at NLL 4.0 and the covered one at 2.0
    assert probe["kvport_stored"]["nll"] == pytest.approx((5 * 4.0 + 2.0) / 6)
    assert "kvport_stored" not in rows[0]["tf"]["real"]  # the parts are not modified


def test_windows_and_horizons_stop_at_available_length(tmp_path: Path) -> None:
    d = run_handoff_eval_finalize(_parts(), repo=_repo(tmp_path))["directions"][
        "qwen3_8b_base_to_llama31_8b"
    ]
    assert list(d["real"]["by_window"]) == ["1-1", "2-16", "17-32"]
    assert list(d["real"]["by_horizon"]) == ["1", "16", "32"]
    assert len(WINDOWS) == 6


def test_arm_present_on_some_docs_uses_only_those(tmp_path: Path) -> None:
    d = run_handoff_eval_finalize(_parts(), repo=_repo(tmp_path))["directions"][
        "qwen3_8b_base_to_llama31_8b"
    ]
    bos = d["real"]["by_window"]["1-1"]["bos_native"]
    assert bos["n"] == 3
    assert bos["recovery_pooled"] == pytest.approx((1.5 - 5) / (1 - 5))


def test_overlap_summary(tmp_path: Path) -> None:
    d = run_handoff_eval_finalize(_parts(), repo=_repo(tmp_path))["directions"][
        "qwen3_8b_base_to_llama31_8b"
    ]
    ov = d["overlap"]
    assert ov["free_run"]["kvport"]["median"] == 10
    assert ov["free_run"]["cold"]["mean"] == 0
    assert ov["free_run"]["kvport"]["survival"]["8"] == 1.0
    assert ov["free_run"]["kvport"]["survival"]["16"] == 0.0
    assert ov["free_run"]["kvport"]["match_at"]["16"] == pytest.approx(10 / 16)
    assert ov["teacher_forced"]["kvport_trunc"]["mean"] == 2
    assert d["trunc_geometry"]["frac_docs_uncovered"] == 1.0


def test_outputs_are_tagged_and_never_touch_other_files(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    other = repo / "artifacts/manifests/unrelated_summary.json"
    other.write_text("{}\n")
    run_handoff_eval_finalize(_parts("smoke"), repo=repo)
    run_handoff_eval_finalize(_parts("full"), repo=repo)
    names = sorted(p.name for p in (repo / "artifacts/manifests").iterdir())
    assert names == [
        "handoff_eval_fineweb_dev_full.json",
        "handoff_eval_fineweb_dev_smoke.json",
        "unrelated_summary.json",
    ]
    assert other.read_text() == "{}\n"
    assert (
        json.loads((repo / "artifacts/manifests/handoff_eval_fineweb_dev_smoke.json").read_text())[
            "run_tag"
        ]
        == "smoke"
    )


def test_handoff_contexts_enter_the_first_document_part_way() -> None:
    texts = [chr(ord("a") + i) * 30 for i in range(DOC_JOIN * 2 + 1)]
    ctx = handoff_contexts(texts)
    assert len(ctx) == 2  # whole groups only
    parts = ctx[0].split("\n\n")
    assert len(parts) == DOC_JOIN
    assert parts[0] == "a" * 20  # the first third of the first document is dropped
    assert parts[1:] == texts[1:DOC_JOIN]


def test_handoff_finalize_speedups_and_quality(tmp_path: Path) -> None:
    def row(ttft: float, cold: float) -> dict[str, Any]:
        return {
            "past": 2047,
            "n_source_tokens": 2081,
            "stages": {"map_ms": ttft - 20.0, "bootstrap_ms": 20.0},
            "ttft_ms": ttft,
            "cold_ms": cold,
            "cold_last_ms": cold - 10.0,
            "cold_sdpa_ms": cold / 2,
            "cold_sdpa_last_ms": cold / 2 - 5.0,
            "nll1": {"native": 1.0, "kvport": 2.0, "cold": 5.0},
            "nll16": {"native": 1.0, "kvport": 3.0, "cold": 5.0},
        }

    parts = [{"elapsed_s": 5.0, "directions": {"d": {"rows": {"2047": [row(100.0, 140.0)] * 4}}}}]
    out = run_handoff_latency_finalize(
        parts, repo=_repo(tmp_path), out_name="handoff_latency_smoke"
    )
    e = out["directions"]["d"]["2047"]
    assert e["speedup"] == pytest.approx(1.4)
    assert e["speedup_vs_cold_last"] == pytest.approx(1.3)
    assert e["speedup_vs_cold_sdpa"] == pytest.approx(0.7)
    assert e["quality_nll1"]["recovery_pooled"] == pytest.approx(0.75)
    assert e["quality_nll16"]["recovery_pooled"] == pytest.approx(0.5)
    assert (tmp_path / "artifacts/manifests/handoff_latency_smoke.json").exists()
