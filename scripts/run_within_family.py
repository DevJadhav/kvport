#!/usr/bin/env python3
"""Overlap launcher: spawn deployed shards, hold finalize until the fit commits.

Never kills or redeploys a running within_family_fit.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modal"))
MANIFESTS = ROOT / "artifacts" / "manifests"
FIT_CALL = MANIFESTS / "within_family_fit_call.txt"
STANDALONE_CALLS = MANIFESTS / "within_family_standalone_shard_calls.json"
STANDALONE_PARTS = MANIFESTS / "within_family_standalone_parts.json"
FIT_RESULT = MANIFESTS / "within_family_fit.json"
STANDALONE_RESULT = MANIFESTS / "within_family_standalone.json"
TRANSFER_RESULT = MANIFESTS / "within_family_transfer.json"
PREVIOUS_TRANSFER = MANIFESTS / "within_family_transfer_previous.json"
WITHIN_FAMILY_REPORT = ROOT / "artifacts" / "reports" / "within_family.md"
PREVIOUS_REPORT = ROOT / "artifacts" / "reports" / "within_family_previous.md"
PROBE_RESULT = MANIFESTS / "within_family_scoring_probe.json"

N_SHARDS = 3
POLL_S = 60


def _call_id(fc: Any) -> str:
    oid = getattr(fc, "object_id", None)
    if oid:
        return str(oid)
    text = str(fc)
    if "fc-" in text:
        start = text.find("fc-")
        end = start
        while end < len(text) and (text[end].isalnum() or text[end] == "-"):
            end += 1
        return text[start:end]
    raise RuntimeError(f"no FunctionCall id on {fc!r}")


def _function_call(call_id: str) -> Any:
    from modal.functions import FunctionCall

    return FunctionCall.from_id(call_id.strip())


def fit_status() -> dict[str, Any]:
    cid = FIT_CALL.read_text().strip()
    fc = _function_call(cid)
    try:
        out = fc.get(timeout=0)
    except TimeoutError:
        return {"running": True, "call_id": cid}
    except Exception as exc:  # noqa: BLE001
        return {"running": False, "call_id": cid, "error": f"{type(exc).__name__}: {exc}"}
    return {"running": False, "call_id": cid, "result": out}


def spawn_standalone_shards() -> dict[str, Any]:
    from modal import Function

    if STANDALONE_CALLS.exists():
        existing = json.loads(STANDALONE_CALLS.read_text())
        if existing.get("call_ids") and len(existing["call_ids"]) == N_SHARDS:
            print(f"standalone shards already spawned: {existing['call_ids']}", flush=True)
            return existing
    fn = Function.from_name("kvport", "within_family_standalone_shard")
    rows: list[dict[str, Any]] = []
    for shard_i in range(N_SHARDS):
        fc = fn.spawn(shard_i, N_SHARDS)
        cid = _call_id(fc)
        rows.append({"shard_i": shard_i, "n_shards": N_SHARDS, "call_id": cid})
        print(f"standalone spawned shard {shard_i}/{N_SHARDS} {cid}", flush=True)
    doc = {
        "task": "standalone",
        "n_shards": N_SHARDS,
        "call_ids": [r["call_id"] for r in rows],
        "shards": rows,
        "finalized": False,
        "spawned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    STANDALONE_CALLS.parent.mkdir(parents=True, exist_ok=True)
    STANDALONE_CALLS.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return doc


def _jsonable(obj: Any) -> Any:
    from kvport.cloud.ridge_checks import _jsonable as _j

    return _j(obj)


def collect_standalone_parts(*, timeout_s: float = 0) -> dict[str, Any] | None:
    doc = json.loads(STANDALONE_CALLS.read_text())
    parts: list[Any | None] = [None] * N_SHARDS
    pending: list[str] = []
    for row in doc["shards"]:
        shard_i = int(row["shard_i"])
        shard_path = MANIFESTS / f"within_family_standalone_shard_{shard_i}.json"
        if shard_path.exists():
            parts[shard_i] = json.loads(shard_path.read_text())
            continue
        fc = _function_call(row["call_id"])
        try:
            part = fc.get(timeout=timeout_s)
        except TimeoutError:
            pending.append(row["call_id"])
            continue
        slim_part = _jsonable(part)
        shard_path.write_text(json.dumps(slim_part, indent=2, sort_keys=True, default=str) + "\n")
        parts[shard_i] = slim_part
        print(f"standalone shard {shard_i} persisted {shard_path}", flush=True)
    if pending or any(p is None for p in parts):
        print(f"standalone still running {len(pending)}/{N_SHARDS} shards: {pending}", flush=True)
        return None
    ready = [p for p in parts if p is not None]
    STANDALONE_PARTS.write_text(json.dumps(ready, indent=2, sort_keys=True, default=str) + "\n")
    print(f"standalone parts persisted {STANDALONE_PARTS} n={len(ready)}", flush=True)
    return {"parts": ready}


def persist_fit_if_done() -> dict[str, Any] | None:
    st = fit_status()
    if st.get("running"):
        print(f"fit still running {st['call_id']}", flush=True)
        return None
    if "error" in st:
        raise RuntimeError(f"fit failed: {st['error']}")
    out = st["result"]
    slim = {k: v for k, v in _jsonable(out).items() if k not in {"r2_K", "r2_V"}}
    FIT_RESULT.write_text(json.dumps(slim, indent=2, sort_keys=True, default=str) + "\n")
    print(f"fit done persisted {FIT_RESULT}", flush=True)
    return out


def finalize_standalone(parts: list[Any]) -> dict[str, Any]:
    from modal import Function

    fn = Function.from_name("kvport", "within_family_standalone_finalize")
    out = fn.remote(parts)
    slim = _jsonable(out)
    STANDALONE_RESULT.write_text(json.dumps(slim, indent=2, sort_keys=True, default=str) + "\n")
    doc = json.loads(STANDALONE_CALLS.read_text())
    doc["finalized"] = True
    doc["finalized_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    STANDALONE_CALLS.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(f"standalone finalized {STANDALONE_RESULT}", flush=True)
    return out


def launch_transfer() -> dict[str, Any]:
    from modal import Function

    fn = Function.from_name("kvport", "within_family_transfer_k")
    fin = Function.from_name("kvport", "within_family_transfer_finalize")
    fcs = [fn.spawn(key) for key in ("12", "1", "all")]
    ids = [_call_id(fc) for fc in fcs]
    (MANIFESTS / "within_family_transfer_k_calls.json").write_text(
        json.dumps({"call_ids": ids, "keys": ["12", "1", "all"]}, indent=2) + "\n"
    )
    print(f"transfer spawned {ids}", flush=True)
    parts = [fc.get() for fc in fcs]
    out = fin.remote(parts)
    slim = _jsonable(out)
    TRANSFER_RESULT.write_text(json.dumps(slim, indent=2, sort_keys=True, default=str) + "\n")
    print(f"transfer done {TRANSFER_RESULT}", flush=True)
    return out


def _k12_row(transfer: dict[str, Any]) -> dict[str, Any]:
    row = transfer.get("k12")
    if isinstance(row, dict):
        return row
    raise RuntimeError(f"transfer result missing k12 row; keys={list(transfer)}")


def decide(transfer: dict[str, Any], standalone: dict[str, Any] | None = None) -> dict[str, Any]:
    from kvport.reproduce import within_family_decision, write_within_family_report

    if standalone is None and STANDALONE_RESULT.exists():
        standalone = json.loads(STANDALONE_RESULT.read_text())
    k12 = _k12_row(transfer)
    native_hs = None
    if standalone:
        native_hs = (standalone.get("hellaswag") or {}).get("acc_norm")
    xfer_hs = (k12.get("hellaswag") or {}).get("acc_norm")
    if native_hs in {None, 0} or xfer_hs is None:
        raise RuntimeError("cannot form HellaSwag retention without native and transfer acc_norm")
    measured = {
        "prefix_ppl_ratio": float(k12["prefix_ppl_ratio"]),
        "hellaswag_retention": float(xfer_hs) / float(native_hs),
        "standalone_ppl": transfer.get("standalone_ppl"),
        "transfer_ppl_k12": k12.get("transfer_ppl"),
        "hellaswag_native_acc_norm": float(native_hs),
        "hellaswag_transfer_acc_norm": float(xfer_hs),
        "k1": transfer.get("k1"),
        "kall": transfer.get("kall"),
    }
    decision = within_family_decision(measured)
    path = write_within_family_report(
        ROOT, measured, note="From the within-family transfer eval (k=12)."
    )
    print(f"decision wrote {path} h1_pass={decision['h1_pass']}", flush=True)
    if decision["h1_pass"]:
        _flip_h1("PASS")
    else:
        _flip_h1("FAIL")
    return decision


def _flip_h1(status: str) -> None:
    path = ROOT / "specs" / "hypotheses.yaml"
    lines = path.read_text().splitlines(keepends=True)
    in_h1 = False
    out: list[str] = []
    for line in lines:
        if line.startswith("  H1:"):
            in_h1 = True
        elif line.startswith("  H") and not line.startswith("  H1:"):
            in_h1 = False
        if in_h1 and line.strip().startswith("status:"):
            line = f"    status: {status}\n"
            in_h1 = False
        out.append(line)
    path.write_text("".join(out))
    print(f"H1 status -> {status}", flush=True)


LEASE_PATH = MANIFESTS / "gpu_lease.json"
CAPTURE_SHARDS = 10


def _release_lease() -> None:
    from controller import WaveLease

    lease = WaveLease(LEASE_PATH)
    cur = lease._read()
    if cur and cur.get("wave") == "within_family":
        lease.release()
        print("within-family GPU lease released", flush=True)
    elif cur is None:
        print("no GPU lease file; treated as released", flush=True)


def after_decision(decision: dict[str, Any]) -> dict[str, Any]:
    from kvport.evaluation.capture_gate import capture_may_launch

    gate = capture_may_launch(ROOT)
    if not decision.get("h1_pass"):
        print("within-family FAIL; capture not launched.", flush=True)
        doc = {"launched": False, "reason": "within-family FAIL", "gate": gate}
        (MANIFESTS / "capture_launch.json").write_text(
            json.dumps(doc, indent=2, default=str) + "\n"
        )
        return doc
    if gate.get("blocked"):
        print(f"capture still blocked: {gate}", flush=True)
        return {"launched": False, "gate": gate}
    import run_capture

    return run_capture.launch_capture()


def _archive_previous() -> None:
    if TRANSFER_RESULT.exists() and not PREVIOUS_TRANSFER.exists():
        PREVIOUS_TRANSFER.write_text(TRANSFER_RESULT.read_text())
        print(f"archived {PREVIOUS_TRANSFER}", flush=True)
    if WITHIN_FAMILY_REPORT.exists() and not PREVIOUS_REPORT.exists():
        PREVIOUS_REPORT.write_text(WITHIN_FAMILY_REPORT.read_text())
        print(f"archived {PREVIOUS_REPORT}", flush=True)


def _ensure_lease(gpu_units: int) -> Any:
    from controller import LeaseError, WaveLease

    lease = WaveLease(LEASE_PATH)
    try:
        lease.heartbeat()
        cur = lease._read()
        if cur and int(cur.get("gpu_units") or 0) < gpu_units:
            lease.release()
            lease.acquire("within_family", gpu_units)
    except LeaseError:
        lease.acquire("within_family", gpu_units)
    return lease


def launch_scoring_probe(n_chunks: int = 4) -> dict[str, Any]:
    from modal import Function

    _ensure_lease(2)
    fn = Function.from_name("kvport", "within_family_scoring_probe")
    out = fn.remote(n_chunks)
    slim = _jsonable(out)
    PROBE_RESULT.write_text(json.dumps(slim, indent=2, sort_keys=True, default=str) + "\n")
    print(f"transfer probe wrote {PROBE_RESULT}", flush=True)
    return slim


def rerun_transfer_then_decide() -> dict[str, Any]:
    """Re-run the transfer eval, then decide against the frozen acceptance bands."""
    _archive_previous()
    _ensure_lease(6)
    transfer = launch_transfer()
    standalone = None
    if STANDALONE_RESULT.exists():
        standalone = json.loads(STANDALONE_RESULT.read_text())
    decision = decide(transfer, standalone)
    after_decision(decision)
    return decision


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "spawn-standalone"
    if cmd == "fit-status":
        print(json.dumps({k: v for k, v in fit_status().items() if k != "result"}, indent=2))
        return 0
    if cmd == "spawn-standalone":
        print(json.dumps(spawn_standalone_shards(), indent=2))
        return 0
    if cmd == "collect-standalone":
        out = collect_standalone_parts(timeout_s=0)
        print("pending" if out is None else "ready")
        return 0 if out is not None else 2
    if cmd == "probe-transfer":
        n = int(argv[1]) if len(argv) > 1 else 4
        out = launch_scoring_probe(n)
        print(json.dumps({k: v for k, v in out.items() if k != "gpu_probe"}, indent=2, default=str))
        return 0 if out.get("blocked") is False else 1
    if cmd == "rerun-transfer":
        decision = rerun_transfer_then_decide()
        return 0 if decision.get("h1_pass") else 1
    if cmd == "decide":
        if not TRANSFER_RESULT.exists():
            raise SystemExit("missing within_family_transfer.json")
        transfer = json.loads(TRANSFER_RESULT.read_text())
        standalone = (
            json.loads(STANDALONE_RESULT.read_text()) if STANDALONE_RESULT.exists() else None
        )
        decision = decide(transfer, standalone)
        after_decision(decision)
        return 0 if decision.get("h1_pass") else 1
    if cmd == "pipeline":
        spawn_standalone_shards()
        from controller import LeaseError, WaveLease

        lease = WaveLease(LEASE_PATH)
        try:
            lease.heartbeat()
        except LeaseError:
            lease.acquire("within_family", 7)
        parts_doc: dict[str, Any] | None = None
        fit_out: dict[str, Any] | None = None
        while parts_doc is None or fit_out is None:
            try:
                lease.heartbeat()
            except LeaseError:
                lease.acquire("within_family", 7)
            if fit_out is None:
                fit_out = persist_fit_if_done()
            if parts_doc is None:
                parts_doc = collect_standalone_parts(timeout_s=0)
            if parts_doc is None or fit_out is None:
                time.sleep(POLL_S)
        standalone = finalize_standalone(parts_doc["parts"])
        transfer = launch_transfer()
        decision = decide(transfer, standalone)
        after_decision(decision)
        return 0 if decision.get("h1_pass") else 1
    raise SystemExit(f"unknown cmd {cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
