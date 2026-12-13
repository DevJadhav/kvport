"""Top-k source layers by head-averaged single-source validation R²."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

K_GRID: tuple[int | str, ...] = (1, 2, 4, 8, 12, "all")
_FORBIDDEN_SPLITS = {"test"}


def refuse_test_split(split: str) -> None:
    if split in _FORBIDDEN_SPLITS:
        raise ValueError("layer selection cannot see test ids")


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    yhat = np.asarray(yhat, dtype=np.float64)
    denom = ((y - y.mean(axis=0)) ** 2).sum()
    if denom <= 0:
        return 1.0 if np.allclose(y, yhat) else 0.0
    return float(1.0 - ((y - yhat) ** 2).sum() / denom)


def r2_matrix(
    y_target: np.ndarray,
    yhat_by_source: np.ndarray,
    *,
    split: str,
) -> np.ndarray:
    """Head-averaged single-source validation R².

    y_target: [L_t, N, ...]  yhat_by_source: [L_s, L_t, N, ...]
    Returns [L_s, L_t]. Validation/selection/dev only.
    """
    refuse_test_split(split)
    y_target = np.asarray(y_target, dtype=np.float64)
    yhat_by_source = np.asarray(yhat_by_source, dtype=np.float64)
    l_s, l_t = yhat_by_source.shape[:2]
    if y_target.shape[0] != l_t:
        raise ValueError("target layer count mismatch")
    out = np.zeros((l_s, l_t), dtype=np.float64)
    for src in range(l_s):
        for tgt in range(l_t):
            out[src, tgt] = r2_score(y_target[tgt], yhat_by_source[src, tgt])
    return out


def mean_kv_r2(r2_k: np.ndarray, r2_v: np.ndarray) -> np.ndarray:
    return 0.5 * (np.asarray(r2_k, dtype=np.float64) + np.asarray(r2_v, dtype=np.float64))


def top_k_layers(
    r2: np.ndarray,
    k: int | str,
) -> list[list[int]]:
    """r2: [L_s, L_t] mean of stripped-K and V. Ties → smaller source index."""
    l_s, l_t = r2.shape
    if k == "all":
        k_int = l_s
    else:
        k_int = int(k)
        if k_int not in {1, 2, 4, 8, 12} and k_int != l_s:
            # allow any positive k in unit tests; grid is {1,2,4,8,12,all}
            if k_int < 1:
                raise ValueError("k must be >= 1")
    if k_int > l_s:
        k_int = l_s
    selected: list[list[int]] = []
    for t in range(l_t):
        keys = np.lexsort((np.arange(l_s), -r2[:, t]))
        chosen = [int(i) for i in keys[:k_int]]
        if len(set(chosen)) != k_int:
            raise AssertionError("top-k produced duplicate layers")
        selected.append(chosen)
    return selected


def top_k_grid(r2: np.ndarray, ks: tuple[int | str, ...] = K_GRID) -> dict[str, list[list[int]]]:
    l_s = r2.shape[0]
    out: dict[str, list[list[int]]] = {}
    for k in ks:
        key = "all" if k == "all" or k == l_s else str(int(k))
        out[key] = top_k_layers(r2, k if k != "all" else "all")
    return out


def selection_hash(selected: list[list[int]]) -> str:
    payload = ";".join(",".join(str(i) for i in row) for row in selected)
    return hashlib.sha256(payload.encode()).hexdigest()


def save_r2_heatmap(path: Path, r2: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, r2, delimiter=",")
