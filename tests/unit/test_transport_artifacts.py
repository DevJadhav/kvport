"""COO transports, full-corpus causality, frozen boundary-heavy slice."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from kvport.data.transport_artifacts import (
    CORE_MODES,
    DIRECTIONS,
    assert_corpus_causality,
    build_doc_transports,
    coo_to_op,
    cpu_transport_docs,
    endpoint_causality_holds,
    freeze_transport_cpu,
    mismatch_heavy_fraction,
    op_to_coo,
    select_boundary_heavy,
)
from kvport.transport.endpoint import EndpointTransport

pytestmark = pytest.mark.cpu


def _spans(pairs: list[tuple[int, int]]) -> torch.Tensor:
    return torch.tensor(pairs, dtype=torch.int64)


def test_coo_roundtrip() -> None:
    s = _spans([(0, 4), (4, 7)])
    t = _spans([(0, 4), (4, 7)])
    op = EndpointTransport().build(s, t)
    restored = coo_to_op(op_to_coo(op))
    assert restored.mode == op.mode
    assert restored.shape == op.shape
    assert restored.row.tolist() == op.row.tolist()
    assert restored.col.tolist() == op.col.tolist()


def test_endpoint_causality_rejects_future_source() -> None:
    s = _spans([(0, 4), (4, 8)])
    t = _spans([(0, 4)])
    op = EndpointTransport().build(s, t)
    assert endpoint_causality_holds(op, s, t)
    broken = coo_to_op(
        {
            "mode": "endpoint",
            "shape": [1, 2],
            "row": [0],
            "col": [1],
            "weight": [1.0],
            "empty_rows": [],
        }
    )
    assert endpoint_causality_holds(broken, s, t) is False


def test_full_corpus_causality_and_four_modes() -> None:
    docs = cpu_transport_docs()
    rows = []
    for doc_id, text in docs:
        for direction in DIRECTIONS:
            row = build_doc_transports(doc_id, text, direction)
            assert set(row.modes) == set(CORE_MODES)
            rows.append(row)
    assert_corpus_causality(rows)
    assert len(rows) == len(docs) * len(DIRECTIONS)


def test_boundary_heavy_is_top_decile() -> None:
    docs = cpu_transport_docs()
    q2l = [build_doc_transports(doc_id, text, DIRECTIONS[0]) for doc_id, text in docs]
    ids = select_boundary_heavy(q2l, frac=0.1)
    k = max(1, int(round(len(q2l) * 0.1)))
    assert len(ids) == k
    ranked = sorted(q2l, key=lambda r: r.heavy_fraction, reverse=True)
    assert ids == [r.doc_id for r in ranked[:k]]
    cutoff = ranked[k - 1].heavy_fraction
    for row in q2l:
        if row.doc_id not in ids:
            assert row.heavy_fraction <= cutoff + 1e-12


def test_mismatch_fraction_bounds() -> None:
    assert mismatch_heavy_fraction(["exact_1to1", "split", "merged", "special"]) == 0.5


def test_freeze_transport_cpu(tmp_path: Path) -> None:
    idx = freeze_transport_cpu(tmp_path)
    assert idx["gpu"] == 0
    assert idx["modes"] == list(CORE_MODES)
    dest = tmp_path / "evals/cross_family/transport"
    bh = json.loads((dest / "boundary_heavy.json").read_text())
    assert bh["definition"] == "top_decile_split_merged_crossing"
    assert bh["ids"]
    payload = json.loads((dest / f"{DIRECTIONS[0]}.json").read_text())
    assert payload[0]["modes"]["endpoint"]["row"]


def test_committed_boundary_heavy_matches_cpu_corpus(repo_root: Path) -> None:
    path = repo_root / "evals/cross_family/transport/boundary_heavy.json"
    assert path.exists()
    committed = json.loads(path.read_text())["ids"]
    docs = cpu_transport_docs()
    q2l = [build_doc_transports(i, t, DIRECTIONS[0]) for i, t in docs]
    assert committed == select_boundary_heavy(q2l, frac=0.1)
