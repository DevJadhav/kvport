"""Shared frozen tensor contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class TokenGrid:
    token_ids: Tensor  # int64 [B, T]
    byte_spans: Tensor  # int64 [B, T, 2] half-open UTF-8; specials = (-1, -1)
    special_mask: Tensor  # bool [B, T]
    position_ids: Tensor  # int64 [B, T]
    tokenizer_revision: str

    @property
    def length(self) -> int:
        return int(self.token_ids.shape[-1])


@dataclass(frozen=True)
class CanonicalCache:
    kv: Tensor  # bf16 [L, 2, B, H_kv, T, D] role 0=K, 1=V
    rope_applied: bool
    grid: TokenGrid
    manifest_hash: str
    capture_point: str = "post_rope"
    model_revision: str = ""
    sampled_q: Tensor | None = None  # bf16 [L, H_q, m, D] (B squeezed) or [L, B, H_q, m, D]


@dataclass(frozen=True)
class SparseOperator:
    """COO transport [T_t, T_s]. Endpoint-causal is a 1:1 gather (unit weights)."""

    row: Tensor  # int64 [nnz]
    col: Tensor  # int64 [nnz]
    weight: Tensor  # float32 [nnz]
    shape: tuple[int, int]
    mode: str
    empty_rows: Tensor  # int64 [n_empty]

    def row_to_col(self) -> Tensor:
        """Primary (argmax-weight) source index per receiver row; -1 if empty."""
        t_t = self.shape[0]
        out = torch.full((t_t,), -1, dtype=torch.int64)
        if self.row.numel() == 0:
            return out
        # last write wins if we iterate in increasing weight; use scatter of max
        weights = self.weight.to(torch.float32)
        # stable: fill in order of increasing weight so max remains
        order = torch.argsort(weights)
        out[self.row[order]] = self.col[order]
        out[self.empty_rows] = -1
        return out


class PromptDataset(ABC):
    @abstractmethod
    def ids(self, split: str) -> tuple[str, ...]: ...

    @abstractmethod
    def load_utf8(self, sample_id: str) -> bytes: ...


class FrozenModelAdapter(ABC):
    @abstractmethod
    def tokenize(self, text: str) -> TokenGrid: ...

    @abstractmethod
    def capture(self, grid: TokenGrid, q_positions: Tensor | None = None) -> CanonicalCache: ...

    @abstractmethod
    def rotary_cos_sin(self, positions: Tensor) -> tuple[Tensor, Tensor]: ...

    @abstractmethod
    def bootstrap(
        self, prefix: CanonicalCache, token_id: Tensor
    ) -> tuple[Tensor, CanonicalCache]: ...


class Transport(ABC):
    @abstractmethod
    def build(self, spans_s: Tensor, spans_t: Tensor) -> SparseOperator: ...


class CacheMapper(ABC):
    @abstractmethod
    def fit(self, train_manifest: str, selection_manifest: str) -> str: ...

    @abstractmethod
    def transform(self, source: CanonicalCache, target_grid: TokenGrid) -> CanonicalCache: ...


class Evaluator(ABC):
    @abstractmethod
    def evaluate(self, candidate_sha: str, split_hash: str, conditions: tuple[str, ...]) -> str: ...
