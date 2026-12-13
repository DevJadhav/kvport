"""Primary mismatch labels (exactly one) plus orthogonal flags."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from torch import Tensor

PRIMARY = ("special", "crossing", "merged", "split", "exact_1to1")
FLAGS = ("digit_run", "multibyte", "whitespace", "punct_code")
PRIORITY = {
    "special": 0,
    "crossing": 1,
    "merged": 2,
    "split": 3,
    "exact_1to1": 4,
}


@dataclass(frozen=True)
class LabelResult:
    primary: np.ndarray  # object [T_t]
    flags: np.ndarray  # uint8 [T_t, 4] digit, multibyte, ws, punct


def _as_numpy(spans: Tensor | NDArray[np.int64]) -> NDArray[np.int64]:
    if isinstance(spans, Tensor):
        return spans.detach().cpu().numpy().astype(np.int64)
    return np.asarray(spans, dtype=np.int64)


def _flags_for(raw: bytes) -> tuple[int, int, int, int]:
    digit = int(any(48 <= b <= 57 for b in raw) and _digit_run(raw))
    multibyte = int(any(b >= 128 for b in raw))
    ws = int(len(raw) > 0 and all(chr(b).isspace() for b in raw if b < 128) or b" " in raw)
    punct = int(any(b in b"{}[]();,.:_=<>/\\#$" for b in raw))
    return digit, multibyte, ws, punct


def _digit_run(raw: bytes) -> bool:
    run = 0
    for b in raw:
        if 48 <= b <= 57:
            run += 1
            if run >= 2:
                return True
        else:
            run = 0
    return False


def label_pairs(
    spans_s: Tensor | NDArray[np.int64],
    spans_t: Tensor | NDArray[np.int64],
    text_bytes: bytes | None = None,
) -> LabelResult:
    s = _as_numpy(spans_s)
    t = _as_numpy(spans_t)
    if s.ndim == 3:
        s = s[0]
    if t.ndim == 3:
        t = t[0]
    n_t = t.shape[0]
    primary = np.empty(n_t, dtype=object)
    flags = np.zeros((n_t, 4), dtype=np.uint8)
    for j in range(n_t):
        c, d = int(t[j, 0]), int(t[j, 1])
        if c < 0 or d < 0:
            primary[j] = "special"
            continue
        if text_bytes is not None:
            flags[j] = _flags_for(text_bytes[c:d])
        overlapping: list[tuple[int, int, int]] = []
        n_inside = 0
        contained = False
        equal = False
        for i in range(s.shape[0]):
            a, b = int(s[i, 0]), int(s[i, 1])
            if a < 0 or b < 0:
                continue
            if a < d and c < b:
                overlapping.append((i, a, b))
            if c <= a and b <= d and (a, b) != (c, d):
                n_inside += 1
            if a == c and b == d:
                equal = True
            if a <= c and d <= b and (a < c or d < b):
                contained = True
        candidates: list[str] = []
        if c < 0 or d < 0:
            candidates.append("special")
        if equal:
            candidates.append("exact_1to1")
        if n_inside >= 2:
            candidates.append("merged")
        if contained:
            candidates.append("split")
        if (
            overlapping
            and "exact_1to1" not in candidates
            and "merged" not in candidates
            and "split" not in candidates
        ):
            candidates.append("crossing")
        if not candidates:
            candidates.append("crossing")
        primary[j] = min(candidates, key=lambda lab: PRIORITY[lab])
    return LabelResult(primary=primary, flags=flags)
