"""One-shot frozen evaluation on the sealed test split.

The test prefix is evaluator-only. This is the single function allowed to mount it,
and only after ``artifacts/manifests/frozen_candidate.json`` is SIGNED with bundle
shas that match the bundles on the volume — you cannot look at test without
first committing to a mapper. Output: ``evals/frozen/final_results.parquet`` (the
only numbers that may enter the abstract) + a signed report.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from kvport.evaluation.gates import DirectionResult, transfer_decision
from kvport.metrics.stats import paired_bootstrap_ci, recovery, wilcoxon_signed

FROZEN_EVAL_SHARDS = 8


class FrozenCandidateError(RuntimeError):
    pass


def _repo() -> Path:
    from kvport.config import ROOT

    return ROOT


def verify_frozen_candidate(
    *, repo: Path | None = None, check_volume: bool = True
) -> dict[str, Any]:
    """Return the SIGNED registry. With ``check_volume`` (the default, used on the
    eval shard where the volume is mounted) also assert each bundle's sha matches
    the on-volume file. The local pipeline calls it with ``check_volume=False``."""
    from kvport.mappers.grid import DIRECTIONS

    repo = repo or _repo()
    reg_path = repo / "artifacts/manifests/frozen_candidate.json"
    if not reg_path.exists():
        raise FrozenCandidateError("no frozen_candidate.json")
    reg = json.loads(reg_path.read_text())
    if reg.get("status") != "SIGNED":
        raise FrozenCandidateError(f"frozen_candidate not SIGNED (status={reg.get('status')})")
    bundles = reg.get("bundles") or {}
    if not bundles or set(bundles) < set(DIRECTIONS):
        raise FrozenCandidateError("SIGNED registry does not cover both gated directions")
    if check_volume:
        from kvport.cloud.cross_family import features_root
        from kvport.provenance import sha256_file

        for direction, ref in bundles.items():
            st = features_root() / "bundles" / f"{ref['stem']}.safetensors"
            if not st.exists():
                raise FrozenCandidateError(f"bundle missing on volume: {ref['stem']}")
            got = sha256_file(st)
            if got != ref["sha256"]:
                raise FrozenCandidateError(
                    f"bundle sha mismatch {direction}: "
                    f"volume {got[:12]} != signed {ref['sha256'][:12]}"
                )
    return reg


def run_frozen_eval_shard(shard_i: int, n_shards: int = FROZEN_EVAL_SHARDS) -> dict[str, Any]:
    """Floor / ceiling / frozen-ridge on a shard of the sealed test docs."""
    from kvport.cloud.cross_family import (
        PAIR,
        _doc,
        _read,
        _score_endpoint_cache,
        _split_docs,
        endpoint_mapped_kv,
        eval_past_len,
        gathered_kv,
        reapply_target_rope,
        suffix_floor_nll,
    )
    from kvport.cloud.within_family import _suffix_nll_full_forward, _suffix_nll_with_cache
    from kvport.config import load_model_config
    from kvport.mappers.bundle import load_bundle
    from kvport.model_io.base import load_hf
    from kvport.provenance import default_manifest, validate_manifest

    validate_manifest(default_manifest(gpu_type="A100-80GB"))
    reg = verify_frozen_candidate()
    print(
        f"frozen-eval shard {shard_i}: frozen candidate {reg['candidate_sha'][:12]} verified",
        flush=True,
    )

    test_ids = _split_docs("test")
    idxs = [i for i in test_ids if i % n_shards == shard_i]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapters: dict[str, Any] = {}

    def adapter(name: str) -> Any:
        if name not in adapters:
            adapters[name] = load_hf(
                load_model_config(name),
                device="cuda" if device.type == "cuda" else "cpu",
                torch_dtype=torch.bfloat16,
            )
        return adapters[name]

    rows: list[dict[str, Any]] = []
    for i in idxs:
        for direction, (src_m, tgt_m) in PAIR.items():
            if src_m == tgt_m:  # control directions are not part of the frozen claim
                continue
            src = _read(_doc("test", src_m, i))
            tgt = _read(_doc("test", tgt_m, i))
            rec = adapter(tgt_m)
            model = rec.loaded.model
            ids = tgt.grid.token_ids.reshape(-1)
            past = eval_past_len(int(ids.shape[0]), int(tgt.kv.shape[-2]))
            if past is None:
                continue
            prefix = past + 1
            dev = next(model.parameters()).device
            ids_d = ids.to(dev)

            nll_ceil = _suffix_nll_full_forward(model, ids_d, prefix).mean().item()
            step = ids_d[past:]
            with torch.no_grad():
                out_f = model(step.unsqueeze(0), use_cache=False)
            nll_floor = suffix_floor_nll(out_f.logits[0].float(), step).mean().item()
            del out_f

            tp = reapply_target_rope(replace(tgt, kv=tgt.kv[..., :past, :].to(dev)), rec)
            nll_native = _suffix_nll_with_cache(model, tp, ids_d, prefix).mean().item()

            stem = reg["bundles"][direction]["stem"]
            bundle = load_bundle(features_root_path() / "bundles" / stem)
            gk, gv = gathered_kv(src, tgt, "endpoint")
            if int(gk.shape[-2]) < 8:
                continue
            mapped = endpoint_mapped_kv(tgt, gk, gv, bundle, dev)
            nll_cand = (
                _score_endpoint_cache(
                    model, tgt, mapped, past, rec, ids_d, prefix, _suffix_nll_with_cache
                )
                .mean()
                .item()
            )

            rows.append(
                {
                    "doc": i,
                    "direction": direction,
                    "nll_floor": nll_floor,
                    "nll_ceil": nll_ceil,
                    "nll_native": nll_native,
                    "nll_cand": nll_cand,
                }
            )
            del src, tgt
        print(f"frozen-eval shard {shard_i} doc {i} ({len(rows)} rows)", flush=True)
    return {"shard": shard_i, "n": len(rows), "rows": rows}


def features_root_path() -> Path:
    from kvport.cloud.cross_family import features_root

    return features_root()


def run_frozen_eval_finalize(
    parts: list[dict[str, Any]], *, repo: Path | None = None
) -> dict[str, Any]:
    """Signed report + evals/frozen/final_results.parquet."""
    import hashlib
    from datetime import UTC, datetime

    import pyarrow as pa
    import pyarrow.parquet as pq

    from kvport.mappers.grid import DIRECTIONS

    repo = repo or _repo()
    reg = verify_frozen_candidate(repo=repo)
    rows = [r for p in parts for r in p.get("rows") or []]
    if not rows:
        raise FrozenCandidateError("no test rows")

    dest = repo / "evals/frozen/final_results.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), dest)

    per_direction: list[dict[str, Any]] = []
    results: list[DirectionResult] = []
    for direction in DIRECTIONS:
        dr = [r for r in rows if r["direction"] == direction]
        nc = np.array([r["nll_cand"] for r in dr])
        nf = np.array([r["nll_floor"] for r in dr])
        ne = np.array([r["nll_ceil"] for r in dr])
        nnat = np.array([r["nll_native"] for r in dr])
        rci = paired_bootstrap_ci(nf - nc, n_boot=10_000, seed=0)
        rec = recovery(-nc, -nf, -ne)
        # Pooled recovery: (LL_cand - LL_floor) / (LL_ceil - LL_floor) on the
        # aggregates. The mean-of-per-doc-ratios (rec["mean"]) has heavy tails
        # when a doc's floor->ceiling gap is small; pooled is the number we
        # report. Both are kept so the spread is visible.
        gap = float(nf.mean() - ne.mean())
        rec_pooled = float((nf.mean() - nc.mean()) / gap) if abs(gap) > 1e-6 else float("nan")
        native_ok_p = float(wilcoxon_signed(nnat, ne)) if len(dr) >= 6 else None
        per_direction.append(
            {
                "direction": direction,
                "n": len(dr),
                "recovery": rec_pooled,
                "recovery_mean_of_ratios": float(rec["mean"]),
                "recovery_excluded": int(rec["excluded"]),
                "kl_reduction_ci_low": float(rci.low),
                "nll_floor": float(nf.mean()),
                "nll_ceil": float(ne.mean()),
                "nll_native": float(nnat.mean()),
                "nll_cand": float(nc.mean()),
                "native_vs_ceil_wilcoxon_p": native_ok_p,
            }
        )
        results.append(DirectionResult(direction, float(rci.low), rec_pooled))

    decision = transfer_decision(results)
    # native cache must track the ceiling for the frozen numbers to be interpretable
    interpretable = all(
        (d["native_vs_ceil_wilcoxon_p"] is None or d["native_vs_ceil_wilcoxon_p"] > 0.05)
        and abs(d["nll_native"] - d["nll_ceil"]) < 0.1
        for d in per_direction
    )
    status = "PASS" if decision["shape"] in ("positive", "asymmetric") and interpretable else "FAIL"

    lines = [
        "# Frozen one-shot test evaluation",
        "",
        f"status: {status}",
        f"signed_at: {datetime.now(UTC).isoformat()}",
        "",
        f"candidate_sha: {reg['candidate_sha']}",
        f"mapper: {reg.get('mapper')}  k={reg.get('k')}  transport={reg.get('transport')}",
        f"n_test_docs: {len(rows) // max(len(DIRECTIONS), 1)}",
        f"g5_shape_on_test: {decision['shape']}",
        f"native_cache_interpretable: {interpretable}",
        "hand_set: false",
        "",
    ]
    for d in per_direction:
        lines.append(
            f"- {d['direction']}: recovery={d['recovery']:.4g} "
            f"(mean-of-ratios={d['recovery_mean_of_ratios']:.4g}, "
            f"excl={d['recovery_excluded']}) "
            f"kl_reduction_ci_low={d['kl_reduction_ci_low']:.4g} "
            f"nll cand/floor/ceil/native={d['nll_cand']:.3g}/{d['nll_floor']:.3g}/"
            f"{d['nll_ceil']:.3g}/{d['nll_native']:.3g}"
        )
    lines.append("")
    body = "\n".join(lines)
    text = body + f"sha256: {hashlib.sha256(body.encode()).hexdigest()}\n"
    (repo / "artifacts/reports/frozen_eval.md").write_text(text)

    summary = {
        "status": status,
        "candidate_sha": reg["candidate_sha"],
        "n_test_docs": len(rows) // max(len(DIRECTIONS), 1),
        "g5_shape_on_test": decision["shape"],
        "native_cache_interpretable": interpretable,
        "directions": per_direction,
        "parquet": str(dest.relative_to(repo)),
        "report_md": text,
    }
    (repo / "artifacts/manifests/frozen_test_eval.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary
