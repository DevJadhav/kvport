"""Text similarity between a generated continuation and a reference text.

Lexical scores (ROUGE-L, unigram F1) are computed on lower-cased whitespace tokens and
need no model. Embedding cosine uses a sentence-embedding model loaded lazily, so the
module imports without ``sentence-transformers`` installed.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

EMBED_MODEL = "BAAI/bge-m3"  # 8192-token window: no truncation at 256 generated tokens


def _words(text: str) -> list[str]:
    return text.lower().split()


def lcs_len(a: list[str], b: list[str]) -> int:
    """Length of the longest common subsequence."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def _f1(overlap: int, n_cand: int, n_ref: int) -> float:
    if overlap == 0 or n_cand == 0 or n_ref == 0:
        return 0.0
    p, r = overlap / n_cand, overlap / n_ref
    return 2 * p * r / (p + r)


def rouge_l_f1(cand: str, ref: str) -> float:
    c, r = _words(cand), _words(ref)
    return _f1(lcs_len(c, r), len(c), len(r))


def unigram_f1(cand: str, ref: str) -> float:
    c, r = _words(cand), _words(ref)
    overlap = sum((Counter(c) & Counter(r)).values())
    return _f1(overlap, len(c), len(r))


def load_embedder(name: str = EMBED_MODEL, device: str | None = None) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device)


def embed(texts: list[str], model: Any, batch_size: int = 16) -> np.ndarray:
    """L2-normalised embeddings ``[n, d]``; empty strings embed as a single space."""
    out = model.encode(
        [t if t.strip() else " " for t in texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(out, dtype=np.float64)


def paired_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine of two aligned, L2-normalised embedding matrices."""
    return np.einsum("ij,ij->i", a, b)


def derangement(n: int, seed: int = 0) -> np.ndarray:
    """A permutation with no fixed points, for a shuffled-document floor."""
    if n < 2:
        raise ValueError("a derangement needs n >= 2")
    rng = np.random.default_rng(seed)
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm


__all__ = [
    "EMBED_MODEL",
    "derangement",
    "embed",
    "lcs_len",
    "load_embedder",
    "paired_cosine",
    "rouge_l_f1",
    "unigram_f1",
]
