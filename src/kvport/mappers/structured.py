"""Low-rank, head-shared, and Kronecker structured maps (storage ablations)."""

from __future__ import annotations

import numpy as np


def lowrank_factor(w: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    r = min(rank, s.shape[0])
    return (u[:, :r] * s[:r]), vt[:r]


def reconstruct_lowrank(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b


def head_shared_mean(weights: list[np.ndarray]) -> np.ndarray:
    return np.mean(np.stack(weights, axis=0), axis=0)


def kronecker_als(
    w: np.ndarray, p_rows: int, p_cols: int, iters: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest rank-1 Kronecker product P ⊗ D minimizing ||W - P⊗D||_F.

    Closed-form via the Van Loan-Pitsianis rearrangement + one SVD (Golub &
    Van Loan), so ``iters`` is unused for the rank-1 case but kept for the
    paper API in case a higher-rank Kronecker sum is added later.
    """
    del iters
    m, n = w.shape
    if m % p_rows or n % p_cols:
        raise ValueError(f"shape {w.shape} not divisible by (p_rows={p_rows}, p_cols={p_cols})")
    d_rows, d_cols = m // p_rows, n // p_cols
    blocks = w.reshape(p_rows, d_rows, p_cols, d_cols).transpose(0, 2, 1, 3)
    r = blocks.reshape(p_rows * p_cols, d_rows * d_cols)
    u, s, vt = np.linalg.svd(r, full_matrices=False)
    p = (np.sqrt(s[0]) * u[:, 0]).reshape(p_rows, p_cols)
    d = (np.sqrt(s[0]) * vt[0]).reshape(d_rows, d_cols)
    return p, d


def reconstruct_kronecker(p: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.kron(p, d)
