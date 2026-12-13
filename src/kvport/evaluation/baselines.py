"""Training-free control constructors."""

from __future__ import annotations

import numpy as np


def random_orthogonal(dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    # snapshot-tested sign convention: positive diagonal of R
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1
    return q * signs


def derangement(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    if n < 2:
        return idx
    perm = rng.permutation(n)
    while np.any(perm == idx):
        perm = rng.permutation(n)
    return perm
