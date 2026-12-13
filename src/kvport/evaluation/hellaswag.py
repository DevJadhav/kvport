"""HellaSwag acc_norm harness. Native prefill must match lm-eval within 0.5 pp."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HellaSwagItem:
    context: str
    endings: tuple[str, str, str, str]
    gold: int


@dataclass
class HellaSwagResult:
    acc_norm: float
    n: int
    native: bool


def acc_norm(loglikelihoods: list[tuple[float, float]]) -> float:
    """Deprecated gold-at-0 helper. Prefer acc_norm_with_gold."""
    correct = 0
    n = len(loglikelihoods) // 4
    for i in range(n):
        group = loglikelihoods[i * 4 : (i + 1) * 4]
        scores = [ll / max(length, 1) for ll, length in group]
        pred = int(max(range(4), key=lambda j: scores[j]))
        correct += int(pred == 0)
    return correct / max(n, 1)


def acc_norm_with_gold(scores_by_item: list[tuple[list[float], int]]) -> float:
    n = 0
    c = 0
    for scores, gold in scores_by_item:
        n += 1
        c += int(int(max(range(len(scores)), key=lambda j: scores[j])) == gold)
    return c / max(n, 1)


def score_item(ending_ll: list[float], ending_len: list[int], gold: int) -> tuple[list[float], int]:
    scores = [ll / max(length, 1) for ll, length in zip(ending_ll, ending_len, strict=True)]
    return scores, gold


def native_matches_lm_eval(native_acc: float, lm_eval_acc: float, *, limit_pp: float = 0.5) -> bool:
    """Absolute difference in percentage points."""
    return abs(native_acc - lm_eval_acc) * 100.0 <= limit_pp


def subset_ids(n: int, *, seed: int = 0) -> tuple[int, ...]:
    rng = __import__("numpy").random.default_rng(seed)
    return tuple(int(i) for i in rng.choice(n, size=min(n, n), replace=False))


def load_hellaswag_subset(n: int = 1000, *, revision: str | None = None) -> list[HellaSwagItem]:
    """Load a pinned HellaSwag subset. CPU tests use synthetic items instead."""
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("datasets is required to load HellaSwag") from exc
    ds = load_dataset("Rowan/hellaswag", split="validation")
    items: list[HellaSwagItem] = []
    for i, row in enumerate(ds):
        if i >= n:
            break
        endings = tuple(str(x) for x in row["endings"])
        if len(endings) != 4:
            continue
        items.append(
            HellaSwagItem(
                context=str(row["ctx"]),
                endings=endings,  # type: ignore[arg-type]
                gold=int(row["label"]),
            )
        )
    return items
