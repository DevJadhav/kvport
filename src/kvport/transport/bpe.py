"""BPE tail-retokenization is a data fact, not assumed away."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetokenizationFact:
    n: int
    n_prefix_changed: int
    rate: float


def prefix_retokenization_rate(
    tokenizer: object,
    texts: list[str],
    suffix: str = "!",
) -> RetokenizationFact:
    """Fraction of prompts whose prefix token ids change when `suffix` is appended."""
    changed = 0
    n = 0
    for text in texts:
        if not text:
            continue
        n += 1
        a = tokenizer(text, add_special_tokens=False)
        b = tokenizer(text + suffix, add_special_tokens=False)
        ids_a = list(a["input_ids"] if isinstance(a, dict) else a.input_ids)
        ids_b = list(b["input_ids"] if isinstance(b, dict) else b.input_ids)
        if ids_b[: len(ids_a)] != ids_a:
            changed += 1
    rate = changed / n if n else 0.0
    return RetokenizationFact(n=n, n_prefix_changed=changed, rate=rate)
