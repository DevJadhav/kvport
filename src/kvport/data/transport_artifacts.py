"""CPU transport artifacts for the sealed cross-family corpus.

COO + 9-class labels per doc for endpoint / strict_prefix / overlap / index_aligned,
both directions. Endpoint causality: A_ji = 0 whenever b_i > d_j. Boundary-heavy
is the top decile of (split + merged + crossing) fraction; ids are frozen.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from kvport.config import ROOT
from kvport.data.cross_family import (
    both_tokenizations_cover_same_bytes,
    fixture_natural_docs,
    llama_like,
    mismatch_source,
    stress_prompt,
    tokenize_pair,
)
from kvport.provenance import sha256_bytes
from kvport.transport.controls import get_transport
from kvport.transport.labels import label_pairs
from kvport.types import SparseOperator, TokenGrid

CORE_MODES: tuple[str, ...] = ("endpoint", "strict_prefix", "overlap", "index_aligned")
DIRECTIONS: tuple[str, ...] = ("qwen3_8b_base_to_llama31_8b", "llama31_8b_to_qwen3_8b_base")
HEAVY_LABELS = frozenset({"split", "merged", "crossing"})


def op_to_coo(op: SparseOperator) -> dict[str, Any]:
    return {
        "mode": op.mode,
        "shape": list(op.shape),
        "row": op.row.tolist(),
        "col": op.col.tolist(),
        "weight": [float(w) for w in op.weight.tolist()],
        "empty_rows": op.empty_rows.tolist(),
    }


def coo_to_op(payload: dict[str, Any]) -> SparseOperator:
    return SparseOperator(
        row=torch.tensor(payload["row"], dtype=torch.int64),
        col=torch.tensor(payload["col"], dtype=torch.int64),
        weight=torch.tensor(payload["weight"], dtype=torch.float32),
        shape=(int(payload["shape"][0]), int(payload["shape"][1])),
        mode=str(payload["mode"]),
        empty_rows=torch.tensor(payload["empty_rows"], dtype=torch.int64),
    )


def endpoint_causality_holds(op: SparseOperator, spans_s: Tensor, spans_t: Tensor) -> bool:
    """Eq. 3.1 / causal-prefix: no mass on a source whose right endpoint exceeds d_j."""
    if op.row.numel() == 0:
        return True
    s = spans_s if spans_s.ndim == 2 else spans_s[0]
    t = spans_t if spans_t.ndim == 2 else spans_t[0]
    for r, c in zip(op.row.tolist(), op.col.tolist(), strict=True):
        if int(s[c, 1]) > int(t[r, 1]):
            return False
    return True


def mismatch_heavy_fraction(primary: Iterable[str]) -> float:
    labs = list(primary)
    n = max(len(labs), 1)
    return sum(1 for x in labs if x in HEAVY_LABELS) / n


@dataclass(frozen=True)
class DocTransport:
    doc_id: str
    direction: str
    text: str
    modes: dict[str, dict[str, Any]]
    labels: list[str]
    heavy_fraction: float
    spans_s: Tensor
    spans_t: Tensor


def _grids_for_direction(text: str, direction: str) -> tuple[TokenGrid, TokenGrid]:
    if direction == DIRECTIONS[0]:
        # Qwen (fine) -> Llama (fine + BOS). Also offer a coarse source for mismatch.
        return tokenize_pair(text, mismatch_source(), llama_like(), rev_s="q", rev_t="l")
    return tokenize_pair(text, llama_like(), mismatch_source(), rev_s="l", rev_t="q")


def build_doc_transports(doc_id: str, text: str, direction: str) -> DocTransport:
    grid_s, grid_t = _grids_for_direction(text, direction)
    if not both_tokenizations_cover_same_bytes(text, grid_s, grid_t):
        raise ValueError(f"{doc_id}: byte reconstruction failed")
    spans_s, spans_t = grid_s.byte_spans[0], grid_t.byte_spans[0]
    modes: dict[str, dict[str, Any]] = {}
    for mode in CORE_MODES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            op = get_transport(mode).build(spans_s, spans_t)
        if mode == "endpoint" and not endpoint_causality_holds(op, spans_s, spans_t):
            raise ValueError(f"{doc_id}: endpoint causality violation")
        modes[mode] = op_to_coo(op)
    labels = label_pairs(spans_s, spans_t, text_bytes=text.encode("utf-8")).primary.tolist()
    return DocTransport(
        doc_id=doc_id,
        direction=direction,
        text=text,
        modes=modes,
        labels=[str(x) for x in labels],
        heavy_fraction=mismatch_heavy_fraction(str(x) for x in labels),
        spans_s=spans_s,
        spans_t=spans_t,
    )


def cpu_transport_docs() -> list[tuple[str, str]]:
    """Small sealed CPU corpus: natural + one of each stress slice (not the 10-GPU capture)."""
    docs = fixture_natural_docs(n=16)
    for sl in (
        "digits",
        "code",
        "multilingual_multibyte",
        "whitespace_punct",
        "boundary_heavy",
    ):
        docs.append((f"stress-{sl}-0", stress_prompt(sl, 0)))
    return docs


def select_boundary_heavy(rows: list[DocTransport], *, frac: float = 0.1) -> list[str]:
    if not 0.0 < frac <= 1.0:
        raise ValueError("frac must be in (0, 1]")
    ranked = sorted(rows, key=lambda r: r.heavy_fraction, reverse=True)
    k = max(1, int(round(len(ranked) * frac)))
    return [r.doc_id for r in ranked[:k]]


def assert_corpus_causality(rows: list[DocTransport]) -> None:
    """Re-verify the endpoint op stored in each row against its already-tokenized spans.

    build_doc_transports raises on this same check at construction time; this
    re-checks the persisted COO round-trip without re-tokenizing every doc.
    """
    for row in rows:
        op = coo_to_op(row.modes["endpoint"])
        if not endpoint_causality_holds(op, row.spans_s, row.spans_t):
            raise ValueError(f"causality violation on {row.doc_id} {row.direction}")


def write_transport_artifacts(
    rows: list[DocTransport],
    dest: Path,
    *,
    boundary_ids: list[str],
) -> dict[str, Any]:
    dest.mkdir(parents=True, exist_ok=True)
    # One JSON per direction listing every doc's COO pointers — keep the tree small.
    by_dir: dict[str, list[dict[str, Any]]] = {d: [] for d in DIRECTIONS}
    for row in rows:
        by_dir[row.direction].append(
            {
                "doc_id": row.doc_id,
                "heavy_fraction": row.heavy_fraction,
                "labels": row.labels,
                "modes": row.modes,
            }
        )
    for direction, payload in by_dir.items():
        path = dest / f"{direction}.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    bh = {
        "definition": "top_decile_split_merged_crossing",
        "frac": 0.1,
        "ids": boundary_ids,
        "n": len(boundary_ids),
        "ids_hash": sha256_bytes(",".join(boundary_ids).encode()),
    }
    (dest / "boundary_heavy.json").write_text(json.dumps(bh, indent=2, sort_keys=True) + "\n")
    index = {
        "task": "transport_artifacts",
        "gpu": 0,
        "modes": list(CORE_MODES),
        "directions": list(DIRECTIONS),
        "n_docs": len({r.doc_id for r in rows}),
        "boundary_heavy_hash": bh["ids_hash"],
        "files": [f"{d}.json" for d in DIRECTIONS] + ["boundary_heavy.json"],
    }
    encoded = json.dumps(index, indent=2, sort_keys=True)
    index["index_sha256"] = sha256_bytes(encoded.encode())
    (dest / "INDEX.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    return index


def freeze_transport_cpu(root: Path | None = None) -> dict[str, Any]:
    root = root or ROOT
    docs = cpu_transport_docs()
    rows: list[DocTransport] = []
    for doc_id, text in docs:
        for direction in DIRECTIONS:
            rows.append(build_doc_transports(doc_id, text, direction))
    assert_corpus_causality(rows)
    # Boundary-heavy from the Qwen->Llama endpoint labels (one ranking).
    q2l = [r for r in rows if r.direction == DIRECTIONS[0]]
    boundary_ids = select_boundary_heavy(q2l, frac=0.1)
    dest = root / "evals" / "cross_family" / "transport"
    return write_transport_artifacts(rows, dest, boundary_ids=boundary_ids)
