"""UTF-8 byte-span extraction. Char offsets from tokenizers are converted to bytes."""

from __future__ import annotations

import numpy as np
import torch

from kvport.types import TokenGrid

SENTINEL = (-1, -1)


class SpanError(ValueError):
    pass


def utf8_prefix_table(text: str) -> np.ndarray:
    """prefix[i] = byte offset of character i; prefix[n] = nbytes."""
    table = np.zeros(len(text) + 1, dtype=np.int64)
    acc = 0
    for i, ch in enumerate(text):
        n = len(ch.encode("utf-8"))
        acc += n
        table[i + 1] = acc
    return table


def char_span_to_byte_span(
    char_start: int, char_end: int, table: np.ndarray, n_chars: int
) -> tuple[int, int]:
    if char_start < 0 or char_end < 0:
        return SENTINEL
    if char_start > n_chars or char_end > n_chars or char_start > char_end:
        raise SpanError(f"invalid char span [{char_start}, {char_end}) n={n_chars}")
    a = int(table[char_start])
    b = int(table[char_end])
    return a, b


def assert_codepoint_boundary(text: str, byte_offset: int) -> None:
    raw = text.encode("utf-8")
    if byte_offset < 0 or byte_offset > len(raw):
        raise SpanError(f"byte offset {byte_offset} out of range")
    if byte_offset < len(raw) and (raw[byte_offset] & 0xC0) == 0x80:
        raise SpanError(f"byte offset {byte_offset} is not a codepoint boundary")


def byte_slice_equals_token(text: str, a: int, b: int, token_text: str) -> bool:
    raw = text.encode("utf-8")
    return raw[a:b].decode("utf-8") == token_text


def spans_from_char_offsets(
    text: str,
    token_ids: list[int],
    char_offsets: list[tuple[int, int]],
    *,
    special_mask: list[bool] | None = None,
    tokenizer_revision: str = "toy",
    add_batch: bool = True,
) -> TokenGrid:
    """Convert HuggingFace *character* offsets into UTF-8 byte spans."""
    table = utf8_prefix_table(text)
    n = len(text)
    t = len(token_ids)
    if special_mask is None:
        special_mask = [(s == 0 and e == 0) or s < 0 for s, e in char_offsets]
    byte_spans = np.zeros((t, 2), dtype=np.int64)
    for i, ((cs, ce), is_special) in enumerate(zip(char_offsets, special_mask, strict=True)):
        if is_special or cs < 0 or ce < 0:
            byte_spans[i] = SENTINEL
            continue
        byte_spans[i] = char_span_to_byte_span(cs, ce, table, n)
        assert_codepoint_boundary(text, int(byte_spans[i, 0]))
        assert_codepoint_boundary(text, int(byte_spans[i, 1]))
    ids = torch.tensor(token_ids, dtype=torch.int64)
    spans = torch.as_tensor(byte_spans, dtype=torch.int64)
    mask = torch.tensor(special_mask, dtype=torch.bool)
    pos = torch.arange(t, dtype=torch.int64)
    if add_batch:
        ids = ids.unsqueeze(0)
        spans = spans.unsqueeze(0)
        mask = mask.unsqueeze(0)
        pos = pos.unsqueeze(0)
    return TokenGrid(
        token_ids=ids,
        byte_spans=spans,
        special_mask=mask,
        position_ids=pos,
        tokenizer_revision=tokenizer_revision,
    )


def concatenate_ordinary_bytes(text: str, grid: TokenGrid, batch: int = 0) -> bytes:
    raw = text.encode("utf-8")
    parts: list[bytes] = []
    spans = grid.byte_spans[batch]
    mask = grid.special_mask[batch]
    prev = 0
    for i in range(spans.shape[0]):
        if bool(mask[i]):
            continue
        a, b = int(spans[i, 0]), int(spans[i, 1])
        if a < prev:
            raise SpanError("spans are not monotone")
        parts.append(raw[a:b])
        prev = b
    return b"".join(parts)


def tokenize_with_hf(tokenizer: object, text: str, revision: str) -> TokenGrid:
    enc = tokenizer(
        text,
        return_offsets_mapping=True,
        add_special_tokens=True,
        return_attention_mask=False,
    )
    ids = list(enc["input_ids"])
    offsets = list(enc["offset_mapping"])
    special = []
    special_ids = set()
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        sid = getattr(tokenizer, name, None)
        if sid is not None:
            special_ids.add(sid)
    for i, tid in enumerate(ids):
        cs, ce = offsets[i]
        special.append(tid in special_ids or (cs == 0 and ce == 0 and tid in special_ids))
        if tid in special_ids:
            special[-1] = True
    # Llama BOS is a special even if offsets are (0, 0)
    return spans_from_char_offsets(
        text, ids, offsets, special_mask=special, tokenizer_revision=revision
    )
