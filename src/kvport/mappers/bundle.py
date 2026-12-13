"""Versioned mapper bundle: safetensors + JSON. Load refuses layout/revision mismatch."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from kvport.provenance import sha256_file


class BundleError(RuntimeError):
    pass


@dataclass
class MapperBundle:
    weights: dict[str, np.ndarray] = field(default_factory=dict)
    biases: dict[str, np.ndarray] = field(default_factory=dict)
    topk: list[list[int]] = field(default_factory=list)
    lambda_: float = 0.01
    transport: str = "endpoint"
    feature_layout_hash: str = ""
    model_revisions: dict[str, str] = field(default_factory=dict)
    parent_hashes: dict[str, str] = field(default_factory=dict)
    sha256: str = ""
    k: int = 1
    l_t: int = 0
    h_t: int = 8
    d_in: int = 0
    d_out: int = 128
    intercept_policy: str = "fit"
    intercept_policy_hash: str = ""

    def key(self, layer: int, head: int, role: str) -> str:
        return f"l{layer}_h{head}_{role}"

    def add(self, layer: int, head: int, role: str, w: np.ndarray, b: np.ndarray) -> None:
        self.weights[self.key(layer, head, role)] = np.ascontiguousarray(w, dtype=np.float32)
        self.biases[self.key(layer, head, role)] = np.ascontiguousarray(b, dtype=np.float32)

    def n_params(self) -> int:
        return int(
            sum(w.size for w in self.weights.values()) + sum(b.size for b in self.biases.values())
        )


def infer_l_t_from_keys(keys: list[str]) -> int:
    """Recover target depth from `l{layer}_h{head}_{role}` keys (pre-l_t manifests)."""
    layers: set[int] = set()
    for key in keys:
        parts = key.split("_")
        if not parts or not parts[0].startswith("l"):
            continue
        layers.add(int(parts[0][1:]))
    return (max(layers) + 1) if layers else 0


def save_bundle(bundle: MapperBundle, path: Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for k, w in bundle.weights.items():
        tensors[f"W_{k}"] = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
        tensors[f"b_{k}"] = torch.from_numpy(
            np.ascontiguousarray(bundle.biases[k], dtype=np.float32)
        )
    st = path.with_suffix(".safetensors")
    save_file(tensors, str(st))
    sha = sha256_file(st)
    bundle.sha256 = sha
    man = {
        "sha256": sha,
        "lambda": bundle.lambda_,
        "transport": bundle.transport,
        "feature_layout_hash": bundle.feature_layout_hash,
        "model_revisions": bundle.model_revisions,
        "parent_hashes": bundle.parent_hashes,
        "topk": bundle.topk,
        "k": bundle.k,
        "l_t": bundle.l_t,
        "h_t": bundle.h_t,
        "d_in": bundle.d_in,
        "d_out": bundle.d_out,
        "n_params": bundle.n_params(),
        "keys": sorted(bundle.weights),
        "intercept_policy": bundle.intercept_policy,
        "intercept_policy_hash": bundle.intercept_policy_hash,
    }
    path.with_suffix(".json").write_text(json.dumps(man, indent=2, sort_keys=True))
    return sha


def load_bundle(
    path: Path,
    *,
    expected_layout: str | None = None,
    expected_revisions: dict[str, str] | None = None,
) -> MapperBundle:
    path = Path(path)
    man = json.loads(path.with_suffix(".json").read_text())
    st = path.with_suffix(".safetensors")
    sha = sha256_file(st)
    if sha != man["sha256"]:
        raise BundleError("bundle checksum mismatch")
    if expected_layout and man["feature_layout_hash"] != expected_layout:
        raise BundleError("feature layout hash mismatch")
    if expected_revisions:
        for name, rev in expected_revisions.items():
            if man["model_revisions"].get(name) != rev:
                raise BundleError(f"model revision mismatch for {name}")
    tensors = load_file(str(st))
    keys = list(man["keys"])
    l_t = int(man["l_t"]) if "l_t" in man else 0
    if l_t <= 0:
        l_t = infer_l_t_from_keys(keys)
    b = MapperBundle(
        topk=man["topk"],
        lambda_=man["lambda"],
        transport=man["transport"],
        feature_layout_hash=man["feature_layout_hash"],
        model_revisions=man["model_revisions"],
        parent_hashes=man["parent_hashes"],
        sha256=sha,
        k=man["k"],
        l_t=l_t,
        h_t=int(man.get("h_t") or 8),
        d_in=int(man.get("d_in") or 0),
        d_out=int(man.get("d_out") or 128),
        intercept_policy=man.get("intercept_policy", "fit"),
        intercept_policy_hash=man.get("intercept_policy_hash", ""),
    )
    if b.l_t <= 0:
        raise BundleError("bundle l_t is 0; cannot apply mapper")
    for key in keys:
        b.weights[key] = tensors[f"W_{key}"].numpy()
        b.biases[key] = tensors[f"b_{key}"].numpy()
    return b
