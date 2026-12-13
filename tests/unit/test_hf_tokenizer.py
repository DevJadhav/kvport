from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvport.config import load_model_config
from kvport.hf_access import hf_token
from kvport.transport.bpe import prefix_retokenization_rate
from kvport.transport.endpoint import EndpointTransport
from kvport.transport.utf8 import concatenate_ordinary_bytes, tokenize_with_hf

pytestmark = pytest.mark.cpu


class _FakeHF:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 3

    def __call__(self, text, return_offsets_mapping=True, add_special_tokens=True, **kwargs):
        ids = [1]
        offsets = [(0, 0)]
        for i, _ch in enumerate(text):
            ids.append(10 + i)
            offsets.append((i, i + 1))
            i + 1
        ids.append(2)
        offsets.append((0, 0))
        return {"input_ids": ids, "offset_mapping": offsets}


def test_tokenize_with_hf_matches_offset_mapping() -> None:
    text = "café"
    tok = _FakeHF()
    grid = tokenize_with_hf(tok, text, "fake")
    assert bool(grid.special_mask[0, 0])
    assert bool(grid.special_mask[0, -1])
    assert concatenate_ordinary_bytes(text, grid) == text.encode("utf-8")
    enc = tok(text)
    content = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if not (s == 0 and e == 0)]
    assert grid.byte_spans[0, content[0]].tolist()[0] == 0


def test_real_hf_tokenizer_offsets_and_identity() -> None:
    cfg = load_model_config("qwen3_8b_base")
    try:
        from transformers import AutoTokenizer
    except ImportError:
        pytest.skip("transformers required")
    try:
        tok = AutoTokenizer.from_pretrained(
            cfg.tokenizer_repo_id,
            revision=cfg.tokenizer_revision,
            token=hf_token(),
        )
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"tokenizer download failed: {exc}")
    text = "The 42 café tokens {code}."
    grid = tokenize_with_hf(tok, text, cfg.tokenizer_revision)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=True)
    assert len(enc["input_ids"]) == grid.length
    rebuilt = concatenate_ordinary_bytes(text, grid)
    assert rebuilt.decode("utf-8") in text or rebuilt == text.encode("utf-8")
    op = EndpointTransport().build(grid.byte_spans[0], grid.byte_spans[0])
    idx = op.row_to_col()
    for j, i in enumerate(idx.tolist()):
        if bool(grid.special_mask[0, j]):
            continue
        assert i == j


def test_llama_same_tokenizer_identity() -> None:
    if not hf_token():
        pytest.skip("HF_TOKEN required for Llama tokenizer")
    cfg = load_model_config("llama31_8b")
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(
            cfg.tokenizer_repo_id, revision=cfg.tokenizer_revision, token=hf_token()
        )
    except Exception as exc:  # noqa: BLE001
        if "403" in str(exc) or "gated" in str(exc).lower():
            pytest.skip("HF_TOKEN set but Llama-3.1 license is not granted on this account")
        raise
    text = "Llama BOS identity check 123."
    grid = tokenize_with_hf(tok, text, cfg.tokenizer_revision)
    assert bool(grid.special_mask[0, 0]), "Llama must mark BOS special"
    op = EndpointTransport().build(grid.byte_spans[0], grid.byte_spans[0])
    for j, i in enumerate(op.row_to_col().tolist()):
        if bool(grid.special_mask[0, j]):
            continue
        assert i == j


def test_bpe_retokenization_logged(tmp_path: Path) -> None:
    cfg = load_model_config("qwen3_8b_base")
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            cfg.tokenizer_repo_id, revision=cfg.tokenizer_revision, token=hf_token()
        )
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"tokenizer download failed: {exc}")
    texts = [
        "hello world",
        "tokenization",
        "café",
        "12345",
        "The quick brown fox",
        "def foo(x): return x",
    ] * 20
    fact = prefix_retokenization_rate(tok, texts, suffix="!")
    assert fact.n == len(texts)
    out = tmp_path / "bpe_retokenization.json"
    out.write_text(
        json.dumps(
            {"n": fact.n, "n_prefix_changed": fact.n_prefix_changed, "rate": fact.rate}, indent=2
        )
        + "\n"
    )
    assert 0.0 <= fact.rate <= 1.0
