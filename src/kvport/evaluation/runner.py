"""Evaluate one experiment cell → MetricsRow parquet."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from torch import Tensor

from kvport.metrics.distribution import DistMetrics, dist_metrics
from kvport.metrics.ppl import prefix_ppl, prefix_suffix_nll
from kvport.metrics.stats import paired_bootstrap_ci, recovery


@dataclass
class MetricsRow:
    cell_id: str
    split: str
    condition: str
    mean_kl: float
    mean_js: float
    top1: float
    top5: float
    prefix_ppl: float | None
    recovery: float | None
    recovery_n: int | None
    recovery_excluded: int | None
    kl_ci_low: float | None
    kl_ci_high: float | None
    mapper_sha: str
    split_hash: str
    manifest: str
    diagnostics: str


def evaluate_logits(cell_id: str, logits_ref, logits_cand) -> DistMetrics:
    return dist_metrics(logits_ref, logits_cand)


def evaluate_cell(
    *,
    cell_id: str,
    split: str,
    logits_native: Tensor,
    logits_by_condition: dict[str, Tensor],
    ll_by_condition: dict[str, np.ndarray] | None = None,
    mapper_sha: str = "",
    split_hash: str = "",
    manifest: str = "",
    min_gap: float = 1e-3,
) -> list[MetricsRow]:
    """Run floor, ceiling, candidate (and any extra conditions) against native logits."""
    rows: list[MetricsRow] = []
    rec_map: dict[str, float | None] = {}
    rec_n = rec_ex = None
    if ll_by_condition is not None and {"floor", "ceiling", "candidate"} <= set(ll_by_condition):
        rec = recovery(
            ll_by_condition["candidate"],
            ll_by_condition["floor"],
            ll_by_condition["ceiling"],
            min_gap=min_gap,
        )
        rec_map["candidate"] = rec["mean"]
        rec_map["floor"] = 0.0
        rec_map["ceiling"] = 1.0
        rec_n = rec["n"]
        rec_ex = rec["excluded"]
    for cond, logits in logits_by_condition.items():
        metrics = dist_metrics(logits_native, logits)
        kl = metrics.kl.detach().cpu().numpy()
        ci = paired_bootstrap_ci(kl, n_boot=10_000, seed=0)
        ppl = None
        rows.append(
            MetricsRow(
                cell_id=cell_id,
                split=split,
                condition=cond,
                mean_kl=metrics.mean_kl,
                mean_js=metrics.mean_js,
                top1=metrics.top1_acc,
                top5=metrics.top5_acc,
                prefix_ppl=ppl,
                recovery=rec_map.get(cond),
                recovery_n=rec_n,
                recovery_excluded=rec_ex,
                kl_ci_low=ci.low,
                kl_ci_high=ci.high,
                mapper_sha=mapper_sha,
                split_hash=split_hash,
                manifest=manifest,
                diagnostics="",
            )
        )
    return rows


def attach_prefix_ppl(
    row: MetricsRow, logits: Tensor, input_ids: Tensor, *, prefix_len: int
) -> MetricsRow:
    nll = prefix_suffix_nll(logits, input_ids, prefix_len=prefix_len)
    return MetricsRow(**{**asdict(row), "prefix_ppl": prefix_ppl(nll)})


def write_rows(path: Path, rows: list[MetricsRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist([asdict(r) for r in rows])
    pq.write_table(table, path)


def row_schema_fields() -> tuple[str, ...]:
    return tuple(MetricsRow.__dataclass_fields__.keys())
