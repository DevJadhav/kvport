"""In-memory prompt dataset used by tests and smoke evals."""

from __future__ import annotations

from kvport.types import PromptDataset


class MemoryDataset(PromptDataset):
    def __init__(self, docs: dict[str, dict[str, bytes]]):
        self._docs = docs

    def ids(self, split: str) -> tuple[str, ...]:
        return tuple(self._docs.get(split, {}).keys())

    def load_utf8(self, sample_id: str) -> bytes:
        for split_docs in self._docs.values():
            if sample_id in split_docs:
                return split_docs[sample_id]
        raise KeyError(sample_id)
