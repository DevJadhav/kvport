#!/usr/bin/env python3
"""Cross-family transfer: gather, ridge fit and evaluation on up to 10 GPUs."""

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
FIT_SHARDS = 10
EVAL_SHARDS = 10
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


def heartbeat() -> None:
    from controller import LeaseError, WaveLease

    try:
        WaveLease(LEASE_PATH).heartbeat()
    except LeaseError:
        print("cross-family lease missing", flush=True)


def _acquire(wave: str, n: int) -> None:
    from controller import WaveLease

    WaveLease(LEASE_PATH).release()
    WaveLease(LEASE_PATH).acquire(wave, n)


def _spawn(name: str, n: int = FIT_SHARDS, *extra: Any) -> list[str]:
    from modal import Function

    fn = Function.from_name("kvport", name)
    fcs = [fn.spawn(i, n, *extra) for i in range(n)]
    ids = [_call_id(fc) for fc in fcs]
    print(f"{name} spawned {ids}", flush=True)
    return ids


def _join(ids: list[str], *, timeout_s: float = 8 * 3600) -> list[dict[str, Any]]:
    deadline = time.time() + timeout_s
    pending = list(ids)
    parts: dict[str, Any] = {}
    errors: list[str] = []
    while pending:
        if time.time() > deadline:
            raise SystemExit(f"timeout joining {pending}")
        heartbeat()
        still: list[str] = []
        for cid in pending:
            try:
                parts[cid] = _function_call(cid).get(timeout=0)
            except TimeoutError:
                still.append(cid)
            except Exception as exc:
                extra = ""
                try:
                    extra = str(_function_call(cid).logs._get_function_call_info())
                except Exception:
                    extra = ""
                errors.append(f"{cid}: {type(exc).__name__}: {exc}\n{extra}")
                print(f"shard failed {cid}: {type(exc).__name__}: {exc}", flush=True)
        pending = still
        if pending:
            print(f"waiting {len(pending)} remain={deadline - time.time():.0f}s", flush=True)
            time.sleep(min(HEARTBEAT_S, 30))
    if errors:
        raise RuntimeError("cross-family join failures:\n" + "\n".join(errors))
    return [parts[i] for i in ids]


def run_wave(fn_name: str, wave: str, n: int = FIT_SHARDS, *extra: Any) -> list[dict[str, Any]]:
    _acquire(wave, n)
    ids = _spawn(fn_name, n, *extra)
    (MANIFESTS / f"{fn_name}_calls.json").write_text(
        json.dumps({"call_ids": ids, "wave": wave}, indent=2) + "\n"
    )
    parts = _join(ids)
    dest = MANIFESTS / f"{fn_name}_parts.json"
    dest.write_text(json.dumps(parts, indent=2, default=str) + "\n")
    return parts


def finalize_eval(parts: list[dict[str, Any]], experiment: str = "") -> dict[str, Any]:
    from modal import Function

    fn = Function.from_name("kvport", "cross_family_finalize")
    out = fn.remote(parts, experiment)
    name = "residual_mlp_band_eval" if experiment else "cross_family_eval"
    (MANIFESTS / f"{name}.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "all"
    if cmd == "gather":
        run_wave("cross_family_gather_shard", "cross_family", FIT_SHARDS)
        return 0
    if cmd == "fit":
        run_wave("cross_family_fit_shard", "cross_family", FIT_SHARDS)
        return 0
    if cmd == "eval":
        parts = run_wave("cross_family_eval_shard", "cross_family", EVAL_SHARDS)
        print(json.dumps(finalize_eval(parts), indent=2, default=str)[:2000])
        return 0
    if cmd == "all":
        run_wave("cross_family_gather_shard", "cross_family", FIT_SHARDS)
        run_wave("cross_family_fit_shard", "cross_family", FIT_SHARDS)
        parts = run_wave("cross_family_eval_shard", "cross_family", EVAL_SHARDS)
        print(json.dumps(finalize_eval(parts), indent=2, default=str)[:2000])
        return 0
    raise SystemExit(f"unknown cmd {cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
