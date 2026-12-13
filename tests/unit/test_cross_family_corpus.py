"""Dual-tokenizer same-bytes, sealed stress ids, contamination, length ratios."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvport.config import load_data_config
from kvport.data.cross_family import (
    CPU_HELLASWAG_CONTEXTS,
    STRESS_SLICES,
    both_tokenizations_cover_same_bytes,
    build_stress_ids,
    dual_tokenize_truncated,
    fixture_natural_docs,
    freeze_cross_family_cpu,
    is_hellaswag_near_duplicate,
    length_ratio,
    llama_like,
    load_cross_family_config,
    mismatch_source,
    n_content_tokens,
    qwen_like,
    ratio_in_band,
    screen_contamination,
    stress_prompt,
    tokenize_pair,
    truncate_to_receiver_bytes,
)
from kvport.data.splits import assert_disjoint, freeze_splits, load_splits

pytestmark = pytest.mark.cpu


def test_cross_family_config_exact_fields() -> None:
    cfg = load_cross_family_config()
    assert cfg.source == "qwen3_8b_base"
    assert cfg.target == "llama31_8b"
    assert cfg.train_docs == 500
    assert cfg.test_docs == 256
    assert cfg.stress_per_slice == 100
    assert cfg.target_seq_len == 1024
    assert cfg.truncate_by == "receiver_tokens"
    assert cfg.byte_consistent_source is True
    assert cfg.hellaswag_near_duplicate_exclusion is True


def test_both_tokenizations_cover_same_bytes() -> None:
    text = "The 42 café tokens {code}."
    grid_s, grid_t = tokenize_pair(text, qwen_like(), llama_like(), rev_s="q", rev_t="l")
    assert both_tokenizations_cover_same_bytes(text, grid_s, grid_t)
    # Coarser source still reconstructs the same bytes.
    grid_c, grid_t2 = tokenize_pair(text, mismatch_source(), llama_like(), rev_s="c", rev_t="l")
    assert both_tokenizations_cover_same_bytes(text, grid_c, grid_t2)


def test_no_partition_overlap() -> None:
    cfg = load_data_config("fineweb_edu")
    m = freeze_splits(cfg)
    assert_disjoint(m)
    stress = build_stress_ids()
    main = set(m.train) | set(m.selection) | set(m.dev) | set(m.test)
    for sl, ids in stress.items():
        assert set(ids).isdisjoint(main), sl
        assert len(set(ids)) == len(ids)
    # slices disjoint from each other
    seen: set[str] = set()
    for ids in stress.values():
        s = set(ids)
        assert s.isdisjoint(seen)
        seen |= s


def test_truncate_receiver_then_source_same_bytes() -> None:
    tok_t = llama_like()
    tok_s = qwen_like()
    text = "abcdefghij" * 20
    cut = truncate_to_receiver_bytes(text, tok_t, max_content=8, revision="l")
    grid_t = __import__("kvport.transport.utf8", fromlist=["tokenize_with_hf"]).tokenize_with_hf(
        tok_t, cut, "l"
    )
    assert n_content_tokens(grid_t) <= 8
    cut2, grid_s, grid_t2 = dual_tokenize_truncated(
        text, tok_s, tok_t, max_content=8, rev_s="q", rev_t="l"
    )
    assert cut2 == cut
    assert both_tokenizations_cover_same_bytes(cut2, grid_s, grid_t2)


def test_length_ratio_in_band() -> None:
    docs = fixture_natural_docs(n=8)
    tok_s, tok_t = qwen_like(), llama_like()
    for _, text in docs:
        _, grid_s, grid_t = dual_tokenize_truncated(
            text, tok_s, tok_t, max_content=1024, rev_s="q", rev_t="l"
        )
        r = length_ratio(n_content_tokens(grid_s), n_content_tokens(grid_t))
        assert ratio_in_band(r), r


def test_hellaswag_near_duplicate_exclusion() -> None:
    planted = (
        "A man is sitting in a diner. He looks at the menu and then orders soup "
        "with extra unique filler words to reach thirteen tokens here now"
    )
    clean = "Unrelated physics notes about ridge regression and UTF-8 byte spans."
    assert is_hellaswag_near_duplicate(planted, list(CPU_HELLASWAG_CONTEXTS)) is True
    assert is_hellaswag_near_duplicate(clean, list(CPU_HELLASWAG_CONTEXTS)) is False
    rows = screen_contamination(
        [("dup", planted), ("ok", clean)],
        list(CPU_HELLASWAG_CONTEXTS),
    )
    assert rows[0].excluded is True and rows[0].reason == "hellaswag_near_duplicate"
    assert rows[1].excluded is False


def test_stress_prompts_cover_five_slices() -> None:
    assert STRESS_SLICES == (
        "digits",
        "code",
        "multilingual_multibyte",
        "whitespace_punct",
        "boundary_heavy",
    )
    for sl in STRESS_SLICES:
        text = stress_prompt(sl, 0)
        assert sl.split("_")[0] in text or "KVPORT_STRESS" in text
        grid_s, grid_t = tokenize_pair(text, qwen_like(), llama_like(), rev_s="q", rev_t="l")
        assert both_tokenizations_cover_same_bytes(text, grid_s, grid_t)


def test_freeze_cross_family_cpu(tmp_path: Path, repo_root: Path) -> None:
    (tmp_path / "artifacts/manifests").mkdir(parents=True)
    (tmp_path / "evals/cross_family").mkdir(parents=True)
    (tmp_path / "artifacts/manifests/data_splits.json").write_text(
        (repo_root / "artifacts/manifests/data_splits.json").read_text()
    )
    man = freeze_cross_family_cpu(tmp_path)
    assert man["capture_launched"] is False
    assert man["gpu"] == 0
    assert man["length_ratio_all_in_band"] is True
    assert man["contamination_excluded"] >= 1
    stress = json.loads((tmp_path / "evals/cross_family/stress_ids.json").read_text())
    assert len(stress["slices"]["digits"]) == 100
    assert "status: PASS" not in (tmp_path / "evals/cross_family/contamination.md").read_text()


def test_committed_stress_ids_stable(repo_root: Path) -> None:
    path = repo_root / "evals/cross_family/stress_ids.json"
    assert path.exists()
    obj = json.loads(path.read_text())
    expected = build_stress_ids()
    assert obj["slices"] == expected
    splits = load_splits(repo_root / "artifacts/manifests/data_splits.json")
    main = set(splits.train) | set(splits.selection) | set(splits.dev) | set(splits.test)
    for ids in obj["slices"].values():
        assert set(ids).isdisjoint(main)
