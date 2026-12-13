#!/usr/bin/env python3
"""10×A100 cross-family capture after within-family PASS.

Heartbeats the capture lease while shards run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "modal"))
sys.path.insert(0, str(ROOT / "scripts"))

MANIFESTS = ROOT / "artifacts" / "manifests"
LEASE_PATH = MANIFESTS / "gpu_lease.json"
LAUNCH = MANIFESTS / "capture_launch.json"
CAPTURE_SHARDS = 10
HEARTBEAT_S = 45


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


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def fit_still_running() -> bool:
    path = MANIFESTS / "within_family_fit_call.txt"
    if not path.exists():
        return False
    try:
        fc = _function_call(path.read_text().strip())
        fc.get(timeout=0)
    except TimeoutError:
        return True
    except Exception:  # noqa: BLE001
        return False
    return False


def heartbeat() -> None:
    from controller import LeaseError, WaveLease

    lease = WaveLease(LEASE_PATH)
    try:
        lease.heartbeat()
    except LeaseError:
        print("capture lease missing; not reclaiming from heartbeat", flush=True)


def launch_capture(*, force: bool = False) -> dict[str, Any]:
    from modal import Function

    from controller import WaveLease
    from kvport.evaluation.capture_gate import capture_may_launch, request_capture

    gate = capture_may_launch(ROOT)
    if gate.get("blocked"):
        doc = {"launched": False, "reason": "within-family reproduction not passed", "gate": gate}
        LAUNCH.write_text(json.dumps(doc, indent=2, default=str) + "\n")
        return doc
    if not force and LAUNCH.exists():
        existing = json.loads(LAUNCH.read_text())
        if existing.get("launched") and existing.get("call_ids"):
            print(f"capture already launched: {existing['call_ids']}", flush=True)
            return existing
    if fit_still_running():
        raise RuntimeError("refusing capture while the within-family fit still holds GPUs")
    from run_within_family import _release_lease

    _release_lease()
    lease = WaveLease(LEASE_PATH)
    cur = lease._read()
    if cur and cur.get("wave") == "capture":
        lease.release()
    WaveLease(LEASE_PATH).acquire("capture", CAPTURE_SHARDS)
    try:
        prep = Function.from_name("kvport", "capture_prepare")
        shard_fn = Function.from_name("kvport", "capture_shard")
    except Exception as exc:  # noqa: BLE001
        req = request_capture(ROOT)
        req["launched"] = False
        req["reason"] = f"within-family PASS but capture Modal functions missing: {exc}"
        LAUNCH.write_text(json.dumps(req, indent=2, default=str) + "\n")
        return req
    print("capture prepare starting", flush=True)
    prep_fc = prep.spawn()
    prep_id = _call_id(prep_fc)
    print(f"capture prepare spawned {prep_id}", flush=True)
    prep_out = None
    while prep_out is None:
        heartbeat()
        try:
            prep_out = _function_call(prep_id).get(timeout=0)
        except TimeoutError:
            print("capture prepare still running", flush=True)
            time.sleep(HEARTBEAT_S)
    if isinstance(prep_out, dict) and prep_out.get("blocked"):
        doc = {
            "launched": False,
            "reason": "prepare blocked (stale within-family report on the worker?)",
            "prepare": _jsonable(prep_out),
        }
        LAUNCH.write_text(json.dumps(doc, indent=2, default=str) + "\n")
        return doc
    heartbeat()
    fcs = [shard_fn.spawn(i, CAPTURE_SHARDS) for i in range(CAPTURE_SHARDS)]
    ids = [_call_id(fc) for fc in fcs]
    doc = {
        "launched": True,
        "wave": "capture",
        "task": "capture",
        "prepare": _jsonable(prep_out),
        "call_ids": ids,
        "n_shards": CAPTURE_SHARDS,
        "sampled_q": "GAP",
    }
    LAUNCH.write_text(json.dumps(doc, indent=2, default=str) + "\n")
    print(f"capture spawned {ids}", flush=True)
    return doc


def poll_capture(*, timeout_s: float = 0) -> dict[str, Any] | None:
    if not LAUNCH.exists():
        return None
    doc = json.loads(LAUNCH.read_text())
    ids = doc.get("call_ids") or []
    if not ids:
        return None
    if doc.get("joined") and doc.get("parts"):
        return doc
    parts: list[dict[str, Any]] = []
    for cid in ids:
        try:
            out = _function_call(cid).get(timeout=timeout_s)
        except TimeoutError:
            return None
        parts.append(_jsonable(out))
    doc["parts"] = parts
    doc["joined"] = True
    LAUNCH.write_text(json.dumps(doc, indent=2, default=str) + "\n")
    return doc


def wait_join(*, timeout_s: float = 6 * 3600) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        heartbeat()
        got = poll_capture(timeout_s=0)
        if got is not None:
            print("capture shards joined", flush=True)
            return got
        remain = deadline - time.time()
        print(f"capture waiting remain={remain:.0f}s", flush=True)
        time.sleep(min(HEARTBEAT_S, max(15, remain)))
    raise TimeoutError("timeout waiting for capture shards")


def finalize_capture() -> dict[str, Any]:
    from modal import Function

    fn = Function.from_name("kvport", "capture_finalize")
    out = fn.remote()
    dest = MANIFESTS / "capture_index.json"
    dest.write_text(json.dumps(_jsonable(out), indent=2, default=str) + "\n")
    print(f"capture INDEX {dest} complete={out.get('complete')}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "launch"
    if cmd == "launch":
        print(json.dumps(launch_capture(force="--force" in argv), indent=2, default=str))
        return 0
    if cmd == "poll":
        out = poll_capture(timeout_s=0)
        print("joined" if out else "pending")
        return 0 if out is not None else 2
    if cmd == "wait":
        wait_join()
        return 0
    if cmd == "finalize":
        print(json.dumps(finalize_capture(), indent=2, default=str)[:2000])
        return 0
    if cmd == "heartbeat":
        heartbeat()
        return 0
    raise SystemExit(f"unknown cmd {cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
