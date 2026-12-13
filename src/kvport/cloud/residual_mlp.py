"""Conditional residual-MLP correction on top of the k=12 endpoint
ridge, targeted at the receiver layers where the linear map has no signal.

The ridge is kept everywhere it works; this stage only trains a zero-init residual MLP
(step-0 == ridge) for the (direction, layer, head, role) triples in ``mlp_targets``.
``evaluation.gates.mlp_decision`` decides per direction whether to freeze the MLP
or fall back to ridge.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from kvport.mappers.bundle import load_bundle
from kvport.mappers.grid import DIRECTIONS, bundle_stem
from kvport.mappers.mlp import ResidualMLP
from kvport.mappers.train import EmaDeclineError, train_residual

MLP_HIDDEN = (1024, 1024)
MLP_EPOCHS = 20
MLP_BATCH = 4096
MLP_LR = 1e-3
MLP_SEEDS = (0, 1, 2)
K12 = 12
LAYER_DIM = 8 * 128
HEAD_DIM = 128
HEADS = 8

# Default band. The ``band_8_15`` experiment replaces it with layers [8, 16) in both directions.
_BAND: dict[str, list[int]] = {
    "qwen3_8b_base_to_llama31_8b": list(range(2, 10)),
    "llama31_8b_to_qwen3_8b_base": [],
}
BAND_EXPERIMENT = "band_8_15"
BAND_LAYERS = list(range(8, 16))
TRAIN_AUDIT_N = 50
WILCOXON_ALPHA_BAND = 0.025


def mlp_experiment() -> str:
    return os.environ.get("KVPORT_MLP_EXPERIMENT", "").strip()


def is_band_experiment() -> bool:
    return mlp_experiment() == BAND_EXPERIMENT


def apply_experiment(experiment: str | None) -> None:
    if experiment:
        os.environ["KVPORT_MLP_EXPERIMENT"] = experiment


def _mlp_root() -> Path:
    from kvport.cloud.cross_family import features_root

    return features_root() / ("mlp_bundles_w6b" if is_band_experiment() else "mlp_bundles")


def _band_layers(direction: str) -> list[int]:
    if is_band_experiment():
        return list(BAND_LAYERS)
    return list(_BAND[direction])


def mlp_scope() -> str:
    return os.environ.get("KVPORT_MLP_SCOPE", "band")


def _n_tgt(direction: str) -> int:
    from kvport.cloud.cross_family import _n_layers

    return _n_layers(direction)[1]


def mlp_targets() -> list[tuple[str, int, int, str]]:
    """(direction, target_layer, head, role) triples that get a residual MLP."""
    scope = mlp_scope()
    out: list[tuple[str, int, int, str]] = []
    for direction in DIRECTIONS:
        layers = list(range(_n_tgt(direction))) if scope == "full" else _band_layers(direction)
        for t in layers:
            for h in range(HEADS):
                for role in ("K", "V"):
                    out.append((direction, t, h, role))
    return out


def _targets_for_shard(shard_i: int, n_shards: int) -> list[tuple[str, int, int, str]]:
    return [g for i, g in enumerate(mlp_targets()) if i % n_shards == shard_i]


def _mlp_name(direction: str, t: int, h: int, role: str) -> str:
    return f"{direction}__endpoint__k12__L{t:02d}_h{h}_{role}"


def _split_doc_indices(split: str) -> list[int]:
    """Document indices for a named split. The band experiment trains on train−audit (450); audit is
    the last 50 train indices. Gather files still live under the train/ prefix."""
    from kvport.cloud.cross_family import _split_docs

    train = _split_docs("train")
    n_audit = TRAIN_AUDIT_N
    if split == "audit":
        return train[-n_audit:]
    if split == "train" and is_band_experiment():
        return train[:-n_audit] if len(train) > n_audit else train
    if split == "train_full":
        return train
    return _split_docs(split)


def _load_split_full(
    split: str, direction: str, role: str, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full (x_role, y_role) fp16 for one split, concatenated over the stride-4
    gathers and placed on ``device``. Loaded once per (direction, role); all
    per-layer/head slicing and the ridge matmul then stay on-device."""
    from kvport.cloud.cross_family import _load_xy

    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    file_split = "train" if split in ("audit", "train_full") else split
    if split == "train" and is_band_experiment():
        file_split = "train"
    for i in _split_doc_indices(split):
        pair = _load_xy(file_split, direction, "endpoint", role.lower(), i)
        if pair is None:
            continue
        x, y = pair
        xs.append(x.to(torch.float16))
        ys.append(y.to(torch.float16))
    if not xs:
        raise RuntimeError(f"no gathers for {direction} {role} {split}")
    return torch.cat(xs, 0).to(device), torch.cat(ys, 0).to(device)


def _ridge_stack(
    bundle: Any, t: int, role: str, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """[d_in, H*D] weight, [H*D] bias for target layer t, one role, on ``device``."""
    w = torch.stack(
        [
            torch.as_tensor(
                bundle.weights[bundle.key(t, h, role)], dtype=torch.float32, device=device
            )
            for h in range(HEADS)
        ],
        dim=1,
    ).reshape(-1, HEADS * HEAD_DIM)
    b = torch.cat(
        [
            torch.as_tensor(
                bundle.biases[bundle.key(t, h, role)], dtype=torch.float32, device=device
            )
            for h in range(HEADS)
        ]
    )
    return w, b


def _mse_t(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(((a.double() - b.double()) ** 2).mean())


def _train_layer_role(
    bundle: Any,
    direction: str,
    t: int,
    role: str,
    heads: list[int],
    xy: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    seeds: tuple[int, ...] = MLP_SEEDS,
) -> list[dict[str, Any]]:
    """Residual MLPs for the given heads of one (direction, t, role). ``xy[split]``
    is (X_full_fp16, Y_full_fp16) already on ``device`` — ridge prediction and
    column slicing stay on-device, no CPU matmul."""
    from kvport.cloud.cross_family import _layer_cols

    cols = torch.as_tensor(_layer_cols(bundle.topk[t]), dtype=torch.long, device=device)
    w_stack, b_stack = _ridge_stack(bundle, t, role, device)

    prep: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for split, (xf, yf) in xy.items():
        xs = xf.index_select(1, cols).float()  # [N, d_in]
        ridge_all = (xs @ w_stack + b_stack).reshape(xs.shape[0], HEADS, HEAD_DIM)
        prep[split] = (xs, ridge_all, yf)

    d_in = int(prep["train"][0].shape[1])
    out: list[dict[str, Any]] = []
    for h in heads:
        o0 = t * LAYER_DIM + h * HEAD_DIM
        Xtr, Rall_tr, Ytr_f = prep["train"]
        Xva, Rall_va, Yva_f = prep["selection"]
        Rtr, Ytr = Rall_tr[:, h], Ytr_f[:, o0 : o0 + HEAD_DIM].float()
        Rva, Yva = Rall_va[:, h], Yva_f[:, o0 : o0 + HEAD_DIM].float()
        ridge_val_mse = _mse_t(Rva, Yva)

        best_mse, best_seed, best_state = ridge_val_mse, None, None
        best_epoch, skipped = 0, []
        use_band = is_band_experiment()
        for seed in seeds:
            model = ResidualMLP(d_in, MLP_HIDDEN, HEAD_DIM, zero_init_last=True).to(device)
            try:
                kw: dict[str, Any] = {
                    "seed": seed,
                    "lr": MLP_LR,
                    "epochs": MLP_EPOCHS,
                    "batch_size": MLP_BATCH,
                }
                if use_band:
                    kw.update(shuffle=True, sel_x=Xva, sel_ridge=Rva, sel_y=Yva)
                log = train_residual(model, Xtr, Rtr, Ytr, **kw)
            except EmaDeclineError as exc:
                skipped.append({"seed": seed, "reason": "ema_decline", "detail": str(exc)[:200]})
                print(
                    f"residual-mlp EMA-skip {direction} L{t} h{h} {role} seed={seed}: {exc}",
                    flush=True,
                )
                continue
            except RuntimeError as exc:
                skipped.append({"seed": seed, "reason": "nan_inf", "detail": str(exc)[:200]})
                print(
                    f"residual-mlp NaN-skip {direction} L{t} h{h} {role} seed={seed}: {exc}",
                    flush=True,
                )
                continue
            with torch.no_grad():
                vm = _mse_t(model(Xva, Rva), Yva)
            if vm < best_mse:
                best_mse, best_seed = vm, seed
                best_epoch = int(log.selected_epoch)
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        row: dict[str, Any] = {
            "direction": direction,
            "t": t,
            "h": h,
            "role": role,
            "d_in": d_in,
            "ridge_val_mse": ridge_val_mse,
            "mlp_val_mse": best_mse,
            "seed": best_seed,
            "improved": best_seed is not None,
            "state": best_state,
            "selected_epoch": best_epoch,
            "skipped_seeds": skipped,
        }
        if "audit" in prep and best_state is not None:
            Xau, Rall_au, Yau_f = prep["audit"]
            Rau, Yau = Rall_au[:, h], Yau_f[:, o0 : o0 + HEAD_DIM].float()
            model = ResidualMLP(d_in, MLP_HIDDEN, HEAD_DIM, zero_init_last=True)
            model.load_state_dict(best_state)
            model.to(device).eval()
            with torch.no_grad():
                row["ridge_audit_mse"] = _mse_t(Rau, Yau)
                row["mlp_audit_mse"] = _mse_t(model(Xau, Rau), Yau)
        out.append(row)
    return out


def _mlp_bundle_src(direction: str) -> Path:
    from kvport.cloud.cross_family import features_root

    return features_root() / "bundles" / bundle_stem(direction, "endpoint", K12)


def run_residual_mlp_shard(
    shard_i: int,
    n_shards: int = 8,
    experiment: str = "",
    smoke: bool = False,
) -> dict[str, Any]:
    """Train + persist the residual MLP for this shard's targets."""
    from kvport.cloud.cross_family import _commit
    from kvport.provenance import default_manifest, sha256_file, validate_manifest

    apply_experiment(experiment or None)
    validate_manifest(default_manifest())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = _mlp_root()
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    targets = _targets_for_shard(shard_i, n_shards)
    if smoke:
        targets = targets[:1]
    print(
        f"residual-mlp shard {shard_i}/{n_shards} experiment={mlp_experiment() or 'historical'} "
        f"smoke={smoke} n_targets={len(targets)} device={device} root={root}",
        flush=True,
    )
    if is_band_experiment():
        print(
            f"residual-mlp train_fit_docs={len(_split_doc_indices('train'))} "
            f"audit_docs={len(_split_doc_indices('audit'))} band={BAND_LAYERS}",
            flush=True,
        )

    by_dr: dict[tuple[str, str], dict[int, list[int]]] = {}
    for direction, t, h, role in targets:
        by_dr.setdefault((direction, role), {}).setdefault(t, []).append(h)

    for (direction, role), t_heads in by_dr.items():
        bundle = load_bundle(_mlp_bundle_src(direction))
        splits = ("train", "selection") + (("audit",) if is_band_experiment() else ())
        xy = {s: _load_split_full(s, direction, role, device) for s in splits}
        print(
            f"residual-mlp shard {shard_i} loaded {direction} {role}: "
            + " ".join(f"{s} {tuple(xy[s][0].shape)}" for s in xy),
            flush=True,
        )
        for t, heads in sorted(t_heads.items()):
            for r in _train_layer_role(bundle, direction, t, role, heads, xy, device=device):
                state = r.pop("state")
                if state is not None:
                    path = root / f"{_mlp_name(direction, t, r['h'], role)}.pt"
                    torch.save(state, path)
                    r["sha"] = sha256_file(path)
                r["scope"] = mlp_scope()
                r["experiment"] = mlp_experiment() or "historical"
                rows.append(r)
                print(
                    f"residual-mlp shard {shard_i} {direction} L{t} h{r['h']} {role} "
                    f"ridge_mse={r['ridge_val_mse']:.4g} mlp_mse={r['mlp_val_mse']:.4g} "
                    f"improved={r['improved']} seed={r['seed']} "
                    f"epoch={r.get('selected_epoch')} skipped={len(r.get('skipped_seeds') or [])}",
                    flush=True,
                )
            _commit()
        del xy
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(
        f"residual-mlp shard {shard_i} done n={len(rows)} elapsed_s={time.perf_counter() - t0:.1f}",
        flush=True,
    )
    return {
        "shard": shard_i,
        "n": len(rows),
        "elapsed_s": time.perf_counter() - t0,
        "experiment": mlp_experiment() or "historical",
        "rows": rows,
    }


def run_residual_mlp_finalize(
    parts: list[dict[str, Any]], experiment: str = "", *, repo: Path | None = None
) -> dict[str, Any]:
    """Assemble the MLP manifest. The MLP-vs-ridge decision is written by the cross-family finalize
    once the mlp_k12_endpoint condition has been scored."""
    from kvport.cloud.cross_family import _commit
    from kvport.config import ROOT

    apply_experiment(experiment or None)
    repo = repo or ROOT
    rows = [r for p in parts for r in p.get("rows") or []]
    keep = (
        "direction",
        "t",
        "h",
        "role",
        "ridge_val_mse",
        "mlp_val_mse",
        "seed",
        "improved",
        "sha",
        "selected_epoch",
        "skipped_seeds",
        "ridge_audit_mse",
        "mlp_audit_mse",
        "experiment",
    )
    manifest = {
        "scope": mlp_scope(),
        "experiment": mlp_experiment() or "historical",
        "hidden": list(MLP_HIDDEN),
        "epochs": MLP_EPOCHS,
        "seeds": list(MLP_SEEDS),
        "n_targets": len(rows),
        "n_improved": sum(1 for r in rows if r.get("improved")),
        "band": BAND_LAYERS if is_band_experiment() else None,
        "targets": [{k: r[k] for k in keep if k in r} for r in rows],
    }
    man_txt = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (_mlp_root() / "manifest.json").write_text(man_txt)
    _commit()
    dest_name = "residual_mlp_band_fit.json" if is_band_experiment() else "residual_mlp_fit.json"
    dest = repo / "artifacts/manifests" / dest_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in manifest.items() if k != "targets"}
    dest.write_text(json.dumps(slim, indent=2) + "\n")
    if is_band_experiment():
        _write_band_audit(repo, rows)
    return manifest


def _write_band_audit(repo: Path, rows: list[dict[str, Any]]) -> None:
    by_dir: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("ridge_audit_mse") is None:
            continue
        by_dir.setdefault(str(r["direction"]), []).append(r)
    lines = [
        "# Layer-band audit reconstruction (held-out last 50 of train)",
        "",
        "split: audit",
        "n_docs: 50",
        "looked_at_dev: false",
        "",
    ]
    for direction, rs in by_dir.items():
        d_r = sum(float(x["ridge_audit_mse"]) for x in rs) / max(len(rs), 1)
        d_m = sum(float(x["mlp_audit_mse"]) for x in rs) / max(len(rs), 1)
        sign = "+" if d_m < d_r else "-"
        n_better = sum(1 for x in rs if float(x["mlp_audit_mse"]) < float(x["ridge_audit_mse"]))
        lines.append(
            f"- {direction}: n={len(rs)} ridge_mse={d_r:.6g} mlp_mse={d_m:.6g} "
            f"sign={sign} n_mlp_better={n_better}"
        )
    lines.append("")
    path = repo / "artifacts/reports/residual_mlp_band_audit.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def endpoint_empty_row_counts() -> dict[str, Any]:
    """CPU fixture empty-row counts for endpoint vs index_aligned (no gather rewrite)."""
    from kvport.data.transport_artifacts import build_doc_transports, cpu_transport_docs

    out: dict[str, Any] = {"n_docs": 0, "endpoint": {}, "index_aligned": {}}
    for doc_id, text in cpu_transport_docs():
        out["n_docs"] += 1
        for direction in DIRECTIONS:
            rec = build_doc_transports(doc_id, text, direction)
            for mode in ("endpoint", "index_aligned"):
                payload = rec.modes[mode]
                d = out[mode].setdefault(direction, {"empty": 0, "rows": 0})
                d["empty"] += len(payload.get("empty_rows") or [])
                d["rows"] += int(payload["shape"][0])
    return out


def build_band_preflight(*, repo: Path | None = None) -> dict[str, Any]:
    from kvport.config import ROOT
    from kvport.data.splits import load_splits
    from kvport.evaluation.candidate import load_registry
    from kvport.provenance import sha256_bytes

    repo = repo or ROOT
    apply_experiment(BAND_EXPERIMENT)
    splits = load_splits()
    registry = load_registry(repo / "artifacts/manifests/frozen_candidate.json")
    cfg = (repo / "configs/mapper/residual_mlp_band.yaml").read_bytes()
    targets = mlp_targets()
    empty = endpoint_empty_row_counts()
    commit = ""
    try:
        import subprocess

        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    except Exception:  # noqa: BLE001
        commit = ""
    payload = {
        "experiment": BAND_EXPERIMENT,
        "transport": "endpoint",
        "k": K12,
        "mapper": "residual_mlp",
        "loss": "mse_only",
        "band_layers": BAND_LAYERS,
        "n_targets": len(targets),
        "n_shards": 10,
        "gpus": 10,
        "seeds": list(MLP_SEEDS),
        "hidden": list(MLP_HIDDEN),
        "train_fit_docs": 450,
        "audit_docs": TRAIN_AUDIT_N,
        "gather": "gathered_kv_zero_fill",
        "volume": "mlp_bundles_w6b",
        "split_hashes": splits.hashes,
        "parent_ridge": registry.get("bundles"),
        "frozen_candidate_status": registry.get("status"),
        "config_sha256": sha256_bytes(cfg),
        "code_commit": commit,
        "wilcoxon_alpha_bonferroni": WILCOXON_ALPHA_BAND,
        "max_ppl_regression": 0.02,
        "remount_test": False,
        "endpoint_empty_rows": empty["endpoint"],
        "index_aligned_empty_rows": empty["index_aligned"],
        "per_direction": True,
    }
    dest = repo / "artifacts/manifests/residual_mlp_band_preflight.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def load_mlp_bundle(
    direction: str, device: str | torch.device = "cpu"
) -> dict[tuple[int, int, str], ResidualMLP]:
    """(t, h, role) -> ResidualMLP for the trained band of one direction. Empty if none."""
    root = _mlp_root()
    bundle = load_bundle(_mlp_bundle_src(direction))
    dev = torch.device(device)
    out: dict[tuple[int, int, str], ResidualMLP] = {}
    for path in sorted(root.glob(f"{direction}__endpoint__k12__L*_h*_*.pt")):
        state = torch.load(path, map_location="cpu")
        stem = path.stem.rsplit("__", 1)[1]  # L02_h3_K
        lt, hh, role = stem.split("_")
        t, h = int(lt[1:]), int(hh[1:])
        d_in = LAYER_DIM * (len(bundle.topk[t]) if bundle.topk else K12)
        model = ResidualMLP(d_in, MLP_HIDDEN, HEAD_DIM, zero_init_last=True)
        model.load_state_dict(state)
        model.eval().to(dev)
        out[(t, h, role)] = model
    return out
