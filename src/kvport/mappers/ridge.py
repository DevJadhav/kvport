"""Closed-form per-head ridge with FP64 stats, centering, Cholesky + SVD fallback.

XtX is shared across the 8 receiver heads of a layer and accumulated in FP64
(on GPU when tensors live there). The inverse is never formed: Cholesky on
(XtX + λI) with SVD fallback if cond > 1e12.

The dense solve runs on CUDA when a GPU is visible: the Cholesky factorisation,
the symmetric-eigenvalue conditioning probe (``eigvalsh``, ~4/3 d³ vs the CPU
path's full ``svd``), and the ``eigh`` pseudo-inverse fallback move to the
device. The CPU path is byte-for-byte unchanged so the ``cpu``-marked unit
tests keep their reference numerics.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

COND_SVD = 1e12
LAMBDA_GRID = (0.0, 1e-4, 1e-2, 1e-1)
PAPER_BASELINE_LAMBDA = 0.01


@dataclass
class RidgeStats:
    xtx: np.ndarray  # [d, d] fp64
    xty: np.ndarray  # [d, d_out] fp64
    x_sum: np.ndarray  # [d]
    y_sum: np.ndarray  # [d_out]
    n: int = 0

    @classmethod
    def empty(cls, d_in: int, d_out: int) -> RidgeStats:
        return cls(
            xtx=np.zeros((d_in, d_in), dtype=np.float64),
            xty=np.zeros((d_in, d_out), dtype=np.float64),
            x_sum=np.zeros(d_in, dtype=np.float64),
            y_sum=np.zeros(d_out, dtype=np.float64),
            n=0,
        )

    def add(self, x: np.ndarray, y: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.xtx += x.T @ x
        self.xty += x.T @ y
        self.x_sum += x.sum(axis=0)
        self.y_sum += y.sum(axis=0)
        self.n += int(x.shape[0])

    def add_torch(self, x, y) -> None:
        """FP64 accumulate; matmul stays on ``x``'s device (GPU when CUDA)."""
        import torch

        x64 = x.to(dtype=torch.float64)
        y64 = y.to(dtype=torch.float64)
        xtx = x64.T @ x64
        xty = x64.T @ y64
        self.xtx += xtx.detach().cpu().numpy()
        self.xty += xty.detach().cpu().numpy()
        self.x_sum += x64.sum(dim=0).detach().cpu().numpy()
        self.y_sum += y64.sum(dim=0).detach().cpu().numpy()
        self.n += int(x64.shape[0])

    def merge(self, other: RidgeStats) -> None:
        """Left-to-right fp64 reduction."""
        self.xtx += other.xtx
        self.xty += other.xty
        self.x_sum += other.x_sum
        self.y_sum += other.y_sum
        self.n += other.n

    def select_columns(self, cols: np.ndarray) -> RidgeStats:
        """Restrict input features to ``cols`` (joint-Gram column selection)."""
        idx = np.asarray(cols, dtype=np.int64)
        return RidgeStats(
            xtx=self.xtx[np.ix_(idx, idx)].copy(),
            xty=self.xty[idx].copy(),
            x_sum=self.x_sum[idx].copy(),
            y_sum=self.y_sum.copy(),
            n=self.n,
        )

    def select_outputs(self, cols: np.ndarray) -> RidgeStats:
        """Restrict outputs to ``cols`` (one target layer out of a joint XtY)."""
        idx = np.asarray(cols, dtype=np.int64)
        return RidgeStats(
            xtx=self.xtx,
            xty=self.xty[:, idx].copy(),
            x_sum=self.x_sum,
            y_sum=self.y_sum[idx].copy(),
            n=self.n,
        )


@dataclass
class RidgeSolution:
    weight: np.ndarray  # [d_in, d_out]
    bias: np.ndarray  # [d_out]
    cond: float
    sigma_min: float
    used_svd: bool
    lambda_: float
    intercept_policy: str = "fit"


def center_stats(stats: RidgeStats) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = stats.n
    xbar = stats.x_sum / n
    ybar = stats.y_sum / n
    xtx_c = stats.xtx - n * np.outer(xbar, xbar)
    xty_c = stats.xty - n * np.outer(xbar, ybar)
    return xtx_c, xty_c, xbar, ybar


def intercept_policy_hash(*, fit_intercept: bool) -> str:
    payload = "fit" if fit_intercept else "none"
    return hashlib.sha256(f"intercept_policy:{payload}".encode()).hexdigest()


def stats_hash(stats: RidgeStats) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(stats.xtx, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(stats.xty, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(stats.x_sum, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(stats.y_sum, dtype=np.float64).tobytes())
    h.update(int(stats.n).to_bytes(8, "little"))
    return h.hexdigest()


def _dense_ridge_solve(
    a: np.ndarray, xty: np.ndarray, cond_threshold: float
) -> tuple[np.ndarray, float, float, bool]:
    """Solve ``a W = xty`` for ridge weights; ``a`` is symmetric positive definite.

    Returns ``(W, cond, sigma_min, used_svd)``. Dispatches to CUDA when a GPU is
    visible (the CPU path's unconditional full SVD is O(d³) with a large constant
    and dominates the cross-family k≥8 bundles). The CPU branch is unchanged; see
    ``_dense_ridge_solve_torch`` for the GPU port.
    """
    try:
        import torch

        use_cuda = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - no torch => CPU path
        use_cuda = False

    if use_cuda:
        return _dense_ridge_solve_torch(a, xty, cond_threshold, device="cuda")

    s = np.linalg.svd(a, compute_uv=False)
    sigma_min = float(s.min())
    cond = float(s.max() / max(s.min(), 1e-30))
    try:
        if cond > cond_threshold:
            raise np.linalg.LinAlgError("ill-conditioned")
        cho = np.linalg.cholesky(a)
        # Cholesky solve: L Lᵀ W = XtY  (never form the inverse).
        z = np.linalg.solve(cho, xty)
        w = np.linalg.solve(cho.T, z)
        return w, cond, sigma_min, False
    except np.linalg.LinAlgError:
        u, s_full, vt = np.linalg.svd(a, full_matrices=False)
        s_inv = np.where(s_full > 1e-12, 1.0 / s_full, 0.0)
        w = (vt.T * s_inv) @ (u.T @ xty)
        return w, cond, sigma_min, True


def _dense_ridge_solve_torch(
    a_np: np.ndarray, xty_np: np.ndarray, cond_threshold: float, *, device: str
) -> tuple[np.ndarray, float, float, bool]:
    """torch port of the numpy branch. ``a`` is symmetric; on CUDA the O(d³) work
    (symmetric-eigenvalue conditioning probe, Cholesky, eigh fallback) runs on the
    device. ``device`` is a parameter so the path is exercisable without a GPU.

    Matches the numpy branch's decisions: exact ``cond`` = σ_max/σ_min from the
    symmetric spectrum (identical to singular values for SPD ``a``), Cholesky solve
    when well-conditioned, spectral pseudo-inverse otherwise. The fallback uses
    ``eigh`` rather than ``svd`` — one eigenvector matrix instead of U and Vh, which
    matters at d≈37k fp64 (~11 GB per dense matrix).
    """
    import torch

    dev = torch.device(device)
    a = torch.as_tensor(a_np, dtype=torch.float64, device=dev)
    xty = torch.as_tensor(xty_np, dtype=torch.float64, device=dev)

    evals = torch.linalg.eigvalsh(a)  # ascending; == singular values for SPD a
    sigma_min = float(evals[0].clamp_min(0.0))
    sigma_max = float(evals[-1].clamp_min(0.0))
    cond = sigma_max / max(sigma_min, 1e-30)
    used_svd = cond > cond_threshold or sigma_min <= 0.0

    if not used_svd:
        L, info = torch.linalg.cholesky_ex(a)
        if int(info.item()) == 0:
            w = torch.cholesky_solve(xty, L)
            return w.detach().cpu().numpy(), cond, sigma_min, False
        used_svd = True  # not numerically PD after all

    # spectral pseudo-inverse: W = Σ_j (q_jᵀ XtY / λ_j) q_j  for λ_j > tol
    lam, q = torch.linalg.eigh(a)
    inv = torch.where(lam > 1e-12, lam.reciprocal(), torch.zeros_like(lam))
    w = q @ (inv.unsqueeze(-1) * (q.mH @ xty))
    return w.detach().cpu().numpy(), cond, sigma_min, True


def solve_ridge(
    stats: RidgeStats,
    lam: float,
    *,
    center: bool = True,
    cond_threshold: float = COND_SVD,
) -> RidgeSolution:
    if stats.n < 1:
        raise ValueError("empty stats")
    if center:
        xtx, xty, xbar, ybar = center_stats(stats)
        policy = "fit"
    else:
        xtx, xty = stats.xtx.copy(), stats.xty.copy()
        xbar = np.zeros_like(stats.x_sum)
        ybar = np.zeros_like(stats.y_sum)
        policy = "none"
    d = xtx.shape[0]
    a = xtx + lam * np.eye(d, dtype=np.float64)
    w, cond, sigma_min, used_svd = _dense_ridge_solve(a, xty, cond_threshold)
    bias = ybar - xbar @ w
    if not np.isfinite(w).all() or not np.isfinite(bias).all():
        raise RuntimeError("non-finite ridge solution")
    return RidgeSolution(
        weight=w,
        bias=bias,
        cond=cond,
        sigma_min=sigma_min,
        used_svd=used_svd,
        lambda_=lam,
        intercept_policy=policy,
    )


def yty_from_rows(y: np.ndarray) -> np.ndarray:
    """Per-output ΣY² needed for Gram-side R² (accumulated like XtX/XtY)."""
    y64 = np.asarray(y, dtype=np.float64)
    return (y64**2).sum(axis=0)


def r2_from_gram(
    stats: RidgeStats,
    yty: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
) -> np.ndarray:
    """Per-output R² of (W, b) on the eval set described by ``stats`` + ``yty``.

    Expanded from Gram identities so scoring a held-out split costs no data
    pass:  RSS_j = ΣY²_j − 2 w_jᵀXᵀY_j − 2 b_j ΣY_j + w_jᵀXᵀX w_j
                   + 2 b_j (ΣX)ᵀw_j + n b_j².
    R² is against the eval-set mean and may go negative; never clipped.
    """
    w = np.asarray(weight, dtype=np.float64)
    b = np.asarray(bias, dtype=np.float64)
    yty = np.asarray(yty, dtype=np.float64)
    n = stats.n
    rss = (
        yty
        - 2.0 * np.einsum("dm,dm->m", w, stats.xty)
        - 2.0 * b * stats.y_sum
        + np.einsum("dm,de,em->m", w, stats.xtx, w, optimize=True)
        + 2.0 * b * (stats.x_sum @ w)
        + n * b**2
    )
    my = stats.y_sum / n
    tss = yty - n * my**2
    return 1.0 - rss / np.maximum(tss, 1e-30)


def solve_ridge_weighted(
    stats: RidgeStats,
    lam: float,
    metric: np.ndarray,
    *,
    center: bool = True,
    cond_threshold: float = COND_SVD,
) -> RidgeSolution:
    """Eq. 3.9: XᵀX W M + λ W = XᵀY M. At λ=0 any SPD M is inert (OLS)."""
    from scipy.linalg import solve_sylvester

    m = np.asarray(metric, dtype=np.float64)
    if center:
        xtx, xty, xbar, ybar = center_stats(stats)
        policy = "fit"
    else:
        xtx, xty = stats.xtx.copy(), stats.xty.copy()
        xbar = np.zeros_like(stats.x_sum)
        ybar = np.zeros_like(stats.y_sum)
        policy = "none"
    if lam == 0.0:
        sol = solve_ridge(stats, 0.0, center=center, cond_threshold=cond_threshold)
        sol.intercept_policy = policy
        return sol
    # A W + λ W M⁻¹ = XtY
    minv = np.linalg.inv(m)
    w = solve_sylvester(xtx, lam * minv, xty)
    bias = ybar - xbar @ w
    s = np.linalg.svd(xtx + lam * np.eye(xtx.shape[0], dtype=np.float64), compute_uv=False)
    return RidgeSolution(
        weight=w,
        bias=bias,
        cond=float(s.max() / max(s.min(), 1e-30)),
        sigma_min=float(s.min()),
        used_svd=False,
        lambda_=lam,
        intercept_policy=policy,
    )


def inertness_curve(
    stats: RidgeStats,
    metric: np.ndarray,
    lambdas: tuple[float, ...] = (0.0, 1e-4, 1e-2, 1.0),
) -> dict[str, list[float] | list[str]]:
    """‖W_M − W_I‖_F / ‖W_I‖_F for each λ."""
    rels: list[float] = []
    for lam in lambdas:
        unweighted = solve_ridge(stats, lam, center=True)
        weighted = solve_ridge_weighted(stats, lam, metric, center=True)
        denom = float(np.linalg.norm(unweighted.weight))
        rel = float(np.linalg.norm(weighted.weight - unweighted.weight) / max(denom, 1e-30))
        rels.append(rel)
    return {"lambda": [float(x) for x in lambdas], "rel_frobenius": rels}


def write_inertness_json(path: Path, curve: dict[str, list[float] | list[str]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(curve, indent=2) + "\n")


def select_lambda(val_kl: dict[float, float], *, split: str) -> float:
    """Λ grid on validation KL only; test paths are unreachable."""
    if split in {"test"}:
        raise ValueError("lambda selection cannot see test ids")
    if split not in {"selection", "dev", "validation"}:
        raise ValueError(f"lambda selection uses validation only, got {split!r}")
    if not val_kl:
        raise ValueError("empty lambda grid")
    return float(min(val_kl, key=val_kl.get))


def mapper_param_count(l_t: int, h_t: int, k: int, h_s: int, d_s: int, d_t: int) -> int:
    return 2 * l_t * h_t * (k * h_s * d_s) * d_t
