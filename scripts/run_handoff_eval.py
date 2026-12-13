#!/usr/bin/env python3
"""Matched-coverage continuation eval and matched-length handoff latency.

    python scripts/run_handoff_eval.py prepare
    python scripts/run_handoff_eval.py eval --dataset fineweb_dev [--n-docs 100] [--n-gen 256]
    python scripts/run_handoff_eval.py handoff [--n-docs 12]
    python scripts/run_handoff_eval.py hellaswag [--n-docs 1000]
    python scripts/run_handoff_eval.py finalize --parts artifacts/manifests/<name>_parts.json

--smoke runs 5 documents (eval: 5 docs x 32 tokens; handoff: 3 contexts) under the tag
"smoke", so a failure costs minutes and can never overwrite a full result: every output
is named ``handoff_<stage>_<dataset>_<tag>``. Each GPU job is reserved in the budget ledger
(``scripts/modal_budget.py``) before it is spawned, and its calls are cancelled if this
driver exits or the job overruns its deadline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "modal", "scripts"):
    sys.path.insert(0, str(ROOT / p))

from modal_budget import Ledger  # noqa: E402
from run_cross_family import _call_id, _function_call  # noqa: E402

MANIFESTS = ROOT / "artifacts" / "manifests"
EVAL = {"gpu": "A100-80GB", "memory_mib": 49_152, "timeout_s": 9_000}
HANDOFF = {"gpu": "H100", "memory_mib": 49_152, "timeout_s": 5_400}
HELLASWAG = {"gpu": "A100-80GB", "memory_mib": 49_152, "timeout_s": 3_600}
GRACE_S = 900  # model load + the document in flight when the deadline passes
POLL_S = 20


def _join(ids: list[str], *, max_seconds: float) -> list[dict[str, Any]]:
    """Wait for every call. On any failure, overrun or interrupt, cancel what is left —
    a spawned call otherwise keeps running (and billing) after the driver is gone."""
    t0 = time.time()
    pending = list(ids)
    parts: dict[str, Any] = {}
    try:
        while pending:
            if time.time() - t0 > max_seconds:
                raise TimeoutError(f"calls overran {max_seconds:.0f}s: {pending}")
            still: list[str] = []
            for cid in pending:
                try:
                    parts[cid] = _function_call(cid).get(timeout=0)
                except TimeoutError:
                    still.append(cid)
            pending = still
            if pending:
                print(f"waiting on {len(pending)} call(s), {time.time() - t0:.0f}s", flush=True)
                time.sleep(POLL_S)
    finally:
        for cid in pending:
            try:
                _function_call(cid).cancel()
                print(f"cancelled {cid}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"cancel {cid} failed: {exc}", flush=True)
    return [parts[i] for i in ids]


def _run(
    fn_name: str, calls: list[tuple], *, res: dict[str, Any], deadline_s: float, note: str
) -> list[dict[str, Any]]:
    from modal import Function

    max_seconds = min(res["timeout_s"], deadline_s + GRACE_S)
    ledger = Ledger()
    entry = ledger.reserve(
        job=fn_name,
        gpu=res["gpu"],
        memory_mib=res["memory_mib"],
        containers=len(calls),
        max_seconds=max_seconds,
        note=note,
    )
    fn = Function.from_name("kvport", fn_name)
    t0 = time.time()
    ids: list[str] = []
    try:
        for args in calls:
            ids.append(_call_id(fn.spawn(*args)))
            print(f"{fn_name} spawned {ids[-1]}", flush=True)  # before anything can fail
        ledger.attach_calls(entry, ids)
        parts = _join(ids, max_seconds=max_seconds + 120)
    except BaseException:
        # nothing spawned may outlive this driver: _join cancels what it was waiting on,
        # and a failure before _join (as when the ledger was unreadable) is caught here
        for cid in ids:
            try:
                _function_call(cid).cancel()
            except Exception as exc:  # noqa: BLE001
                print(f"cancel {cid} failed: {exc}", flush=True)
        # charge the wall-clock actually used by every container, then re-raise
        ledger.settle(entry, [time.time() - t0] * len(calls), status="failed")
        raise
    cost = ledger.settle(entry, [float(p.get("elapsed_s") or time.time() - t0) for p in parts])
    print(f"{fn_name}: ~${cost:.2f}; ledger total ${ledger.spent():.2f}", flush=True)
    return parts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare", "eval", "handoff", "hellaswag", "finalize"))
    ap.add_argument("--dataset", default="fineweb_dev")
    ap.add_argument("--n-docs", type=int, default=None)
    ap.add_argument("--n-gen", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--shards", type=int, default=2, help="containers (one direction each at 2)")
    ap.add_argument("--deadline", type=float, default=None, help="seconds before a shard stops")
    ap.add_argument("--no-free-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parts", default=None, help="finalize: an existing parts JSON")
    args = ap.parse_args()

    from kvport.cloud import handoff_eval

    tag = args.tag or ("smoke" if args.smoke else "full")
    if args.stage == "prepare":
        from modal import Function

        out = Function.from_name("kvport", "handoff_prepare").remote()
        print(json.dumps(out, indent=2))
        return 0

    if args.stage == "finalize":
        parts_path = Path(args.parts)
        parts = json.loads(parts_path.read_text())
        name = parts_path.name.removesuffix("_parts.json")
        if name.startswith("handoff_latency"):
            out = handoff_eval.run_handoff_latency_finalize(parts, repo=ROOT, out_name=name)
        elif name.startswith("handoff_hellaswag"):
            out = handoff_eval.run_handoff_hellaswag_finalize(parts, repo=ROOT, out_name=name)
        else:
            out = handoff_eval.run_handoff_eval_finalize(parts, repo=ROOT, out_name=name)
        print(f"wrote artifacts/manifests/{name}.json")
        return 0

    if args.stage == "eval":
        n_docs = args.n_docs or (5 if args.smoke else handoff_eval.EVAL_DOCS)
        n_gen = args.n_gen or (32 if args.smoke else handoff_eval.N_GEN)
        deadline = args.deadline or (1_200.0 if args.smoke else 8_100.0)
        name = f"handoff_eval_{args.dataset}_{tag}"
        calls = [
            (i, args.shards, args.dataset, n_docs, n_gen, tag, not args.no_free_run, deadline)
            for i in range(args.shards)
        ]
        parts = _run(
            "handoff_eval_shard",
            calls,
            res=EVAL,
            deadline_s=deadline,
            note=f"{args.dataset} {n_docs}x{n_gen} tag={tag}",
        )
        (MANIFESTS / f"{name}_parts.json").write_text(json.dumps(parts, default=str) + "\n")
        out = handoff_eval.run_handoff_eval_finalize(parts, repo=ROOT, out_name=name)
    elif args.stage == "hellaswag":
        n_items = args.n_docs or (20 if args.smoke else handoff_eval.HELLASWAG_ITEMS)
        deadline = args.deadline or (900.0 if args.smoke else 2_400.0)
        name = f"handoff_hellaswag_{tag}"
        parts = _run(
            "handoff_hellaswag_shard",
            [(i, args.shards, n_items, tag, deadline) for i in range(args.shards)],
            res=HELLASWAG,
            deadline_s=deadline,
            note=f"{n_items} items tag={tag}",
        )
        (MANIFESTS / f"{name}_parts.json").write_text(json.dumps(parts, default=str) + "\n")
        out = handoff_eval.run_handoff_hellaswag_finalize(parts, repo=ROOT, out_name=name)
    else:
        n_docs = args.n_docs or (3 if args.smoke else handoff_eval.HANDOFF_DOCS)
        deadline = args.deadline or (1_500.0 if args.smoke else 3_000.0)
        name = f"handoff_latency_{tag}"
        parts = _run(
            "handoff_latency_shard",
            [(i, args.shards, n_docs) for i in range(args.shards)],
            res=HANDOFF,
            deadline_s=deadline,
            note=f"{n_docs} contexts tag={tag}",
        )
        (MANIFESTS / f"{name}_parts.json").write_text(json.dumps(parts, default=str) + "\n")
        out = handoff_eval.run_handoff_latency_finalize(parts, repo=ROOT, out_name=name)
    print(f"wrote artifacts/manifests/{name}.json (complete={out.get('complete', True)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
