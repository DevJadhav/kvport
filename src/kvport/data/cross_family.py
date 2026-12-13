"""Sealed cross-family corpus (CPU). No capture.

Truncate so the receiver (Llama) tokenization is <= target_seq_len content
tokens; the source tokenizes the identical UTF-8 byte span. Stress ids are
seed-derived and disjoint from the FineWeb split manifest. HellaSwag
near-duplicates are excluded by overlapping word n-grams.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from kvport.config import CONFIGS, ROOT, FrozenModel, load_yaml
from kvport.data.splits import SPLIT_PATH, SplitManifest, assert_disjoint, load_splits
from kvport.provenance import sha256_bytes
from kvport.transport.utf8 import concatenate_ordinary_bytes, tokenize_with_hf
from kvport.types import TokenGrid

STRESS_SLICES: tuple[str, ...] = (
    "digits",
    "code",
    "multilingual_multibyte",
    "whitespace_punct",
    "boundary_heavy",
)
NGRAM_N = 13
RATIO_LO = 0.9
RATIO_HI = 1.15


class CrossFamilyConfig(FrozenModel):
    source: Literal["qwen3_8b_base"]
    target: Literal["llama31_8b"]
    train_docs: int = Field(ge=1)
    selection_docs: int = Field(ge=1)
    dev_docs: int = Field(ge=1)
    test_docs: int = Field(ge=1)
    stress_per_slice: int = Field(ge=1)
    target_seq_len: int = Field(ge=2)
    calibration_stride: int = Field(ge=1)
    split_seed: int
    truncate_by: Literal["receiver_tokens"]
    byte_consistent_source: bool
    hellaswag_near_duplicate_exclusion: bool


class GranularityTokenizer:
    """CPU stand-in for a pair of HF tokenizers: ``width`` Unicode chars per token."""

    def __init__(self, width: int = 1, *, adds_bos: bool = False, revision: str = "toy"):
        if width < 1:
            raise ValueError("width must be >= 1")
        self.width = width
        self.adds_bos = adds_bos
        self.revision = revision
        self.bos_token_id = 0 if adds_bos else None
        self.eos_token_id = None
        self.pad_token_id = None

    def __call__(
        self,
        text: str,
        return_offsets_mapping: bool = True,
        add_special_tokens: bool = True,
        **kwargs: Any,
    ) -> dict[str, list]:
        del return_offsets_mapping, kwargs
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if self.adds_bos and add_special_tokens:
            ids.append(0)
            offsets.append((0, 0))
        i = 0
        tid = 1
        n = len(text)
        while i < n:
            j = min(i + self.width, n)
            ids.append(tid)
            tid += 1
            offsets.append((i, j))
            i = j
        return {"input_ids": ids, "offset_mapping": offsets}


def load_cross_family_config(name: str = "cross_family") -> CrossFamilyConfig:
    return CrossFamilyConfig.model_validate(load_yaml(CONFIGS / "data" / f"{name}.yaml"))


def qwen_like() -> GranularityTokenizer:
    return GranularityTokenizer(width=1, adds_bos=False, revision="qwen-like")


def llama_like() -> GranularityTokenizer:
    return GranularityTokenizer(width=1, adds_bos=True, revision="llama-like")


def mismatch_source() -> GranularityTokenizer:
    """Coarser source grid so split/merged/crossing labels appear."""
    return GranularityTokenizer(width=2, adds_bos=False, revision="coarse-src")


def tokenize_pair(
    text: str,
    tok_s: object,
    tok_t: object,
    *,
    rev_s: str,
    rev_t: str,
) -> tuple[TokenGrid, TokenGrid]:
    return tokenize_with_hf(tok_s, text, rev_s), tokenize_with_hf(tok_t, text, rev_t)


def both_tokenizations_cover_same_bytes(text: str, grid_s: TokenGrid, grid_t: TokenGrid) -> bool:
    raw = text.encode("utf-8")
    return (
        concatenate_ordinary_bytes(text, grid_s) == raw
        and concatenate_ordinary_bytes(text, grid_t) == raw
    )


def n_content_tokens(grid: TokenGrid) -> int:
    return int((~grid.special_mask[0]).sum().item())


def truncate_to_receiver_bytes(text: str, tok_t: object, max_content: int, revision: str) -> str:
    """Cut at the UTF-8 end of the last kept receiver content token."""
    if max_content < 1:
        raise ValueError(f"max_content must be >= 1, got {max_content}")
    grid = tokenize_with_hf(tok_t, text, revision)
    spans = grid.byte_spans[0]
    mask = grid.special_mask[0]
    content = [i for i in range(spans.shape[0]) if not bool(mask[i])]
    if len(content) <= max_content:
        return text
    last = content[max_content - 1]
    cut = int(spans[last, 1])
    return text.encode("utf-8")[:cut].decode("utf-8")


def length_ratio(n_source: int, n_target: int) -> float:
    if n_target <= 0:
        raise ValueError("receiver content length must be positive")
    return n_source / n_target


def ratio_in_band(ratio: float, lo: float = RATIO_LO, hi: float = RATIO_HI) -> bool:
    return lo <= ratio <= hi


def word_ngrams(text: str, n: int = NGRAM_N) -> set[str]:
    words = text.lower().split()
    if not words:
        return set()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def is_hellaswag_near_duplicate(text: str, references: list[str], *, n: int = NGRAM_N) -> bool:
    grams = word_ngrams(text, n)
    if not grams:
        return False
    for ref in references:
        if grams & word_ngrams(ref, n):
            return True
    return False


def stress_doc_id(slice_name: str, i: int, seed: int) -> str:
    return sha256_bytes(f"stress:{seed}:{slice_name}:{i}".encode())[:16]


def build_stress_ids(cfg: CrossFamilyConfig | None = None) -> dict[str, list[str]]:
    cfg = cfg or load_cross_family_config()
    return {
        sl: [stress_doc_id(sl, i, cfg.split_seed) for i in range(cfg.stress_per_slice)]
        for sl in STRESS_SLICES
    }


def assert_stress_disjoint(stress: dict[str, list[str]], splits: SplitManifest) -> None:
    main = set(splits.train) | set(splits.selection) | set(splits.dev) | set(splits.test)
    seen: set[str] = set()
    for sl, ids in stress.items():
        s = set(ids)
        if s & main:
            raise ValueError(f"stress slice {sl} overlaps FineWeb partitions")
        if s & seen:
            raise ValueError(f"stress slice {sl} overlaps another stress slice")
        if len(s) != len(ids):
            raise ValueError(f"stress slice {sl} has duplicate ids")
        seen |= s


def stress_prompt(slice_name: str, i: int) -> str:
    """Constructed stress text. Unique per (slice, i) so n-gram exclusion is stable."""
    tag = f"KVPORT_STRESS_{slice_name}_{i}"
    if slice_name == "digits":
        return f"{tag} " + ("0123456789" * 40) + f" id={i}"
    if slice_name == "code":
        return (
            f"{tag}\ndef fn_{i}(xs):\n    return [x + {i} for x in xs]\n{{ }} [ ] ( ) # comment\n"
        ) * 8
    if slice_name == "multilingual_multibyte":
        return f"{tag} café 日本語 العربية naïve 𝄞 token-{i} " * 12
    if slice_name == "whitespace_punct":
        return f"{tag}\n\t  {{}}[];,:._=<>/\\#$  \n  " * 16 + f" punct-{i}"
    if slice_name == "boundary_heavy":
        # Mixed granularity bait: digit runs + BPE-ish English + punctuation.
        return f"{tag} tokenization{i} 42" + "ab" * 30 + " café-code_{} " * 10
    raise ValueError(f"unknown stress slice {slice_name}")


def build_stress_corpus(cfg: CrossFamilyConfig | None = None) -> dict[str, dict[str, str]]:
    cfg = cfg or load_cross_family_config()
    ids = build_stress_ids(cfg)
    return {
        sl: {doc_id: stress_prompt(sl, i) for i, doc_id in enumerate(ids[sl])}
        for sl in STRESS_SLICES
    }


# Frozen HellaSwag-like contexts for CPU contamination checks (no dataset download).
CPU_HELLASWAG_CONTEXTS: tuple[str, ...] = (
    "A man is sitting in a diner. He looks at the menu and then",
    "A woman walks into a hardware store looking for a hammer so she can",
    "Kids are playing soccer in a park until one of them kicks the ball",
)


def fixture_natural_docs(*, n: int = 40, seed: int = 20260825) -> list[tuple[str, str]]:
    """Short constructed 'FineWeb-like' docs for CPU dual-tokenizer checks."""
    out: list[tuple[str, str]] = []
    for i in range(n):
        text = (
            f"Document {i} of the sealed CPU corpus. "
            f"The receiver tokenization of this English paragraph is truncated "
            f"so both models cover the same UTF-8 bytes. Unique token {seed}-{i}."
        )
        doc_id = sha256_bytes(f"cpu-corpus:{seed}:{i}".encode())[:16]
        out.append((doc_id, text))
    return out


@dataclass(frozen=True)
class ContaminationRow:
    doc_id: str
    excluded: bool
    reason: str | None


def screen_contamination(
    docs: list[tuple[str, str]],
    references: list[str],
    *,
    enabled: bool = True,
) -> list[ContaminationRow]:
    rows: list[ContaminationRow] = []
    for doc_id, text in docs:
        if enabled and is_hellaswag_near_duplicate(text, references):
            rows.append(ContaminationRow(doc_id, True, "hellaswag_near_duplicate"))
        else:
            rows.append(ContaminationRow(doc_id, False, None))
    return rows


def render_contamination_markdown(rows: list[ContaminationRow]) -> str:
    n_ex = sum(1 for r in rows if r.excluded)
    lines = [
        "# Cross-family contamination screen",
        "",
        "HellaSwag near-duplicate exclusion: overlapping word 13-grams.",
        f"screened: {len(rows)}",
        f"excluded: {n_ex}",
        "",
        "| doc_id | excluded | reason |",
        "| --- | --- | --- |",
    ]
    for r in rows:
        lines.append(f"| {r.doc_id} | {str(r.excluded).lower()} | {r.reason or ''} |")
    return "\n".join(lines) + "\n"


def dual_tokenize_truncated(
    text: str,
    tok_s: object,
    tok_t: object,
    *,
    max_content: int,
    rev_s: str,
    rev_t: str,
) -> tuple[str, TokenGrid, TokenGrid]:
    cut = truncate_to_receiver_bytes(text, tok_t, max_content, rev_t)
    grid_s, grid_t = tokenize_pair(cut, tok_s, tok_t, rev_s=rev_s, rev_t=rev_t)
    if not both_tokenizations_cover_same_bytes(cut, grid_s, grid_t):
        raise ValueError(
            "source and receiver ordinary bytes do not reconstruct the truncated UTF-8"
        )
    return cut, grid_s, grid_t


def measure_length_ratios(
    docs: list[tuple[str, str]],
    tok_s: object,
    tok_t: object,
    *,
    max_content: int,
    rev_s: str,
    rev_t: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for doc_id, text in docs:
        cut, grid_s, grid_t = dual_tokenize_truncated(
            text, tok_s, tok_t, max_content=max_content, rev_s=rev_s, rev_t=rev_t
        )
        ns, nt = n_content_tokens(grid_s), n_content_tokens(grid_t)
        ratio = length_ratio(ns, nt)
        rows.append(
            {
                "doc_id": doc_id,
                "n_bytes": len(cut.encode("utf-8")),
                "n_source": ns,
                "n_target": nt,
                "ratio": ratio,
                "in_band": ratio_in_band(ratio),
            }
        )
    return rows


def freeze_cross_family_cpu(root: Path | None = None) -> dict[str, Any]:
    """Write sealed CPU artifacts. Does not capture K/V and launches nothing."""
    root = root or ROOT
    cfg = load_cross_family_config()
    split_path = (
        root / "artifacts" / "manifests" / "data_splits.json" if root != ROOT else SPLIT_PATH
    )
    splits = load_splits(split_path)
    assert_disjoint(splits)
    stress = build_stress_ids(cfg)
    assert_stress_disjoint(stress, splits)

    tok_s, tok_t = qwen_like(), llama_like()
    natural = fixture_natural_docs(n=40, seed=cfg.split_seed)
    planted = (
        "A man is sitting in a diner. He looks at the menu and then orders soup "
        "with extra unique filler words to reach thirteen tokens here now"
    )
    screened = natural + [("planted-hs-dup", planted)]
    rows = screen_contamination(
        screened,
        list(CPU_HELLASWAG_CONTEXTS),
        enabled=cfg.hellaswag_near_duplicate_exclusion,
    )
    ratios = measure_length_ratios(
        natural,
        tok_s,
        tok_t,
        max_content=cfg.target_seq_len,
        rev_s=tok_s.revision,
        rev_t=tok_t.revision,
    )
    mean_ratio = sum(r["ratio"] for r in ratios) / max(len(ratios), 1)

    seal_dir = root / "evals" / "cross_family"
    seal_dir.mkdir(parents=True, exist_ok=True)
    stress_path = seal_dir / "stress_ids.json"
    cont_path = seal_dir / "contamination.md"
    ratio_path = seal_dir / "length_ratios.json"
    stress_payload = {
        "split_seed": cfg.split_seed,
        "stress_per_slice": cfg.stress_per_slice,
        "slices": stress,
        "hashes": {sl: sha256_bytes(",".join(ids).encode()) for sl, ids in stress.items()},
    }
    stress_path.write_text(json.dumps(stress_payload, indent=2, sort_keys=True) + "\n")
    cont_path.write_text(render_contamination_markdown(rows))
    ratio_body = {
        "mean_ratio": mean_ratio,
        "band": [RATIO_LO, RATIO_HI],
        "n": len(ratios),
        "all_in_band": all(r["in_band"] for r in ratios),
        "rows": ratios,
    }
    ratio_path.write_text(json.dumps(ratio_body, indent=2, sort_keys=True) + "\n")

    man = {
        "task": "corpus_seal",
        "gpu": 0,
        "capture_launched": False,
        "source": cfg.source,
        "target": cfg.target,
        "split_hashes": splits.hashes,
        "stress_hashes": stress_payload["hashes"],
        "truncate_by": cfg.truncate_by,
        "byte_consistent_source": cfg.byte_consistent_source,
        "mean_length_ratio": mean_ratio,
        "length_ratio_all_in_band": ratio_body["all_in_band"],
        "contamination_excluded": sum(1 for r in rows if r.excluded),
    }
    encoded = json.dumps(man, indent=2, sort_keys=True)
    man["manifest_sha256"] = sha256_bytes(encoded.encode())
    dest = root / "artifacts" / "manifests" / "cross_family_seal.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n")
    return man
