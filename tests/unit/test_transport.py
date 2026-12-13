"""Transport goldens, identity, controls, labels, gather."""

from __future__ import annotations

import time

import pytest
import torch

from kvport.transport.controls import DEFAULT_TRANSPORT, get_transport
from kvport.transport.endpoint import EndpointTransport, endpoint_indices, is_one_to_one
from kvport.transport.gather import dense_matrix, gather, gather_kv, gather_weighted
from kvport.transport.labels import FLAGS, PRIMARY, label_pairs
from kvport.transport.strict import strict_prefix_indices
from kvport.transport.utf8 import (
    concatenate_ordinary_bytes,
    spans_from_char_offsets,
    utf8_prefix_table,
)

pytestmark = pytest.mark.cpu


def _spans(pairs: list[tuple[int, int]]) -> torch.Tensor:
    return torch.tensor(pairs, dtype=torch.int64)


def test_transport_spec_examples() -> None:
    s = _spans([(0, 4), (4, 7)])
    t = _spans([(0, 4), (4, 7)])
    idx = endpoint_indices(s, t)
    assert idx.tolist() == [0, 1]
    s = _spans([(0, 3), (3, 8)])
    t = _spans([(0, 3), (3, 5), (5, 8)])
    assert endpoint_indices(s, t).tolist() == [0, 0, 1]
    labs = label_pairs(s, t).primary.tolist()
    assert labs[0] == "exact_1to1"
    assert labs[1] == "split"
    assert labs[2] == "split"
    s = _spans([(0, 2), (2, 4)])
    t = _spans([(0, 4)])
    assert endpoint_indices(s, t).tolist() == [1]
    assert label_pairs(s, t).primary.tolist() == ["merged"]


def test_single_source_inside_is_not_merged() -> None:
    # spec: merged only when two or more source intervals are strictly inside T_j
    s = _spans([(1, 3)])
    t = _spans([(0, 5)])
    assert label_pairs(s, t).primary.tolist() != ["merged"]
    assert label_pairs(s, t).primary.tolist() == ["crossing"]


def test_endpoint_matches_spec_goldens() -> None:
    test_transport_spec_examples()


def test_endpoint_is_one_to_one_per_row() -> None:
    s = _spans([(0, 3), (3, 8), (8, 10)])
    t = _spans([(0, 3), (3, 5), (5, 8), (8, 10)])
    op = EndpointTransport().build(s, t)
    assert is_one_to_one(op)


def test_strict_prefix_never_includes_own_bytes() -> None:
    s = _spans([(0, 4), (4, 7)])
    t = _spans([(0, 4), (4, 7)])
    idx = strict_prefix_indices(s, t)
    # j=0 c=0 → empty; j=1 c=4 → source 0 (b=4<=4), never own token 1
    assert idx.tolist() == [-1, 0]


def test_default_transport_is_endpoint() -> None:
    assert DEFAULT_TRANSPORT == "endpoint"
    assert get_transport(None).mode == "endpoint"
    assert get_transport("index_aligned").mode == "index_aligned"


def test_overlap_rows_sum_to_one_when_covered() -> None:
    s = _spans([(0, 4), (4, 8)])
    t = _spans([(2, 6)])
    op = get_transport("overlap").build(s, t)
    mat = dense_matrix(op)
    covered = mat.sum(dim=1) > 0
    assert torch.allclose(mat[covered].sum(dim=1), torch.ones(int(covered.sum())), atol=1e-6)


def test_gather_matches_dense_matmul() -> None:
    s = _spans([(0, 4), (4, 8)])
    t = _spans([(0, 4), (4, 8)])
    op = EndpointTransport().build(s, t)
    cache = torch.randn(2, 2, 8)
    got = gather(cache, op)
    mat = dense_matrix(op)
    ref = torch.einsum("ts,htd->hsd", mat, cache.float())
    assert torch.allclose(got.float(), ref, atol=1e-6)


def test_char_spans_cover_text_ascii() -> None:
    text = "hello"
    grid = spans_from_char_offsets(
        text, [1, 2, 3, 4, 5], [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], special_mask=[False] * 5
    )
    assert concatenate_ordinary_bytes(text, grid) == text.encode()


def test_char_to_byte_roundtrip_utf8() -> None:
    for text in ["नमस्ते", "👋", "café", "a\u0301"]:
        raw = text.encode("utf-8")
        table = utf8_prefix_table(text)
        rebuilt = b""
        for i, ch in enumerate(text):
            a, b = int(table[i]), int(table[i + 1])
            piece = raw[a:b]
            assert piece.decode("utf-8") == ch
            rebuilt += piece
        assert rebuilt == raw


def test_bos_has_explicit_sentinel_span() -> None:
    text = "hi"
    grid = spans_from_char_offsets(
        text, [0, 1, 2], [(0, 0), (0, 1), (1, 2)], special_mask=[True, False, False]
    )
    assert grid.byte_spans[0, 0].tolist() == [-1, -1]
    assert bool(grid.special_mask[0, 0])


def test_labels_on_spec_examples() -> None:
    test_transport_spec_examples()


def test_stress_fixtures_tokenize_label_transport(repo_root) -> None:
    from kvport.model_io.base import ToyAdapter
    from kvport.transport.endpoint import EndpointTransport, is_one_to_one

    adapter = ToyAdapter(seed=0)
    files = list((repo_root / "tests/golden/stress").glob("*.txt"))
    assert len(files) >= 5
    for path in files:
        text = path.read_text(encoding="utf-8")
        grid = adapter.tokenize(text)
        op = EndpointTransport().build(grid.byte_spans[0], grid.byte_spans[0])
        assert is_one_to_one(op)
        labs = label_pairs(grid.byte_spans, grid.byte_spans, text.encode("utf-8"))
        assert set(labs.primary).issubset(set(PRIMARY))
        assert labs.flags.shape[-1] == len(FLAGS)


def test_endpoint_2k_tokens_under_5ms() -> None:
    t = 2048
    s = torch.stack([torch.arange(t) * 2, torch.arange(t) * 2 + 2], dim=-1)
    endpoint_indices(s, s)  # warmup
    t0 = time.perf_counter()
    endpoint_indices(s, s)
    assert (time.perf_counter() - t0) < 0.005


def test_multibyte_golden() -> None:
    text = "éé"
    grid = spans_from_char_offsets(text, [1, 2], [(0, 1), (1, 2)], special_mask=[False, False])
    assert concatenate_ordinary_bytes(text, grid) == text.encode("utf-8")
    assert grid.byte_spans[0].tolist() == [[0, 2], [2, 4]]
    op = EndpointTransport().build(grid.byte_spans[0], grid.byte_spans[0])
    assert op.row_to_col().tolist() == [0, 1]


def test_eos_and_pad_sentinels() -> None:
    text = "hi"
    grid = spans_from_char_offsets(
        text,
        [1, 2, 3, 4],
        [(0, 0), (0, 1), (1, 2), (0, 0)],
        special_mask=[True, False, False, True],
    )
    assert grid.byte_spans[0, 0].tolist() == [-1, -1]
    assert grid.byte_spans[0, 3].tolist() == [-1, -1]
    assert bool(grid.special_mask[0, 0]) and bool(grid.special_mask[0, 3])


def test_label_flags_and_special_priority() -> None:
    text = "42 café {}"
    s = _spans([(0, 2), (2, 3), (3, 8), (8, 9), (9, 11)])
    t = _spans([(-1, -1), (0, 2), (3, 8), (9, 11)])
    labs = label_pairs(s, t, text.encode("utf-8"))
    assert labs.primary[0] == "special"
    assert labs.primary[1] == "exact_1to1"
    assert int(labs.flags[1, 0]) == 1  # digit_run on "42"
    assert int(labs.flags[2, 1]) == 1  # multibyte on "café" slice
    assert int(labs.flags[3, 3]) == 1  # punct on "{}"


def test_k_argmax_gather_v_weighted() -> None:
    s = _spans([(0, 4), (4, 6)])
    t = _spans([(2, 6)])
    op = get_transport("overlap").build(s, t)
    assert op.row.numel() > 1
    keys = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    values = keys.clone()
    k_out, v_out = gather_kv(keys, values, op)
    gathered_k = gather(keys, op)
    weighted_v = gather_weighted(values, op)
    assert torch.allclose(k_out, gathered_k)
    assert torch.allclose(v_out, weighted_v)
    assert not torch.allclose(gathered_k, weighted_v)


def test_index_aligned_and_replicate_are_controls() -> None:
    s = _spans([(0, 3), (3, 8)])
    t = _spans([(0, 4), (4, 8)])
    with pytest.warns(UserWarning, match="CONTROL"):
        idx_op = get_transport("index_aligned").build(s, t)
    with pytest.warns(UserWarning, match="CONTROL"):
        rep_op = get_transport("replicate").build(s, t)
    assert idx_op.row_to_col()[:2].tolist() == [0, 1]
    assert DEFAULT_TRANSPORT not in ("index_aligned", "replicate")
    assert get_transport(None).mode == "endpoint"
    assert rep_op.mode == "replicate"
