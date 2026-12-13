"""Lexical text-similarity scores and the shuffled-document floor."""

from __future__ import annotations

import numpy as np
import pytest

from kvport.metrics.text_sim import derangement, lcs_len, paired_cosine, rouge_l_f1, unigram_f1

pytestmark = pytest.mark.cpu


def test_lcs_len() -> None:
    assert lcs_len(list("abcde"), list("ace")) == 3
    assert lcs_len(list("abc"), list("xyz")) == 0
    assert lcs_len([], list("abc")) == 0


def test_identical_and_disjoint_texts() -> None:
    assert rouge_l_f1("the cat sat", "the cat sat") == pytest.approx(1.0)
    assert unigram_f1("the cat sat", "The Cat Sat") == pytest.approx(1.0)  # case-insensitive
    assert rouge_l_f1("the cat sat", "dogs run fast") == 0.0
    assert unigram_f1("", "anything") == 0.0


def test_rouge_l_respects_order_unigram_does_not() -> None:
    a, b = "one two three four", "four three two one"
    assert unigram_f1(a, b) == pytest.approx(1.0)
    assert rouge_l_f1(a, b) == pytest.approx(0.25)


def test_partial_overlap_f1() -> None:
    # candidate 4 words, reference 2 words, 2 shared: P=0.5, R=1.0 -> F1=2/3
    assert unigram_f1("a b c d", "a b") == pytest.approx(2 / 3)
    assert rouge_l_f1("a b c d", "a b") == pytest.approx(2 / 3)


def test_paired_cosine_rowwise() -> None:
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert paired_cosine(a, b).tolist() == [1.0, 0.0]


def test_derangement_has_no_fixed_points() -> None:
    for n in (2, 3, 50):
        perm = derangement(n, seed=1)
        assert sorted(perm.tolist()) == list(range(n))
        assert not np.any(perm == np.arange(n))
    with pytest.raises(ValueError):
        derangement(1)
