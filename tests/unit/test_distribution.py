from __future__ import annotations

import json
import math

import pytest
import torch

from kvport.metrics.distribution import dist_metrics, kl_bernoulli

pytestmark = pytest.mark.cpu


def test_kl_js_on_spec_goldens(repo_root, numerics) -> None:
    doc = json.loads((repo_root / "tests/golden/toy_metrics/bernoulli.json").read_text())
    got = kl_bernoulli(doc["p"], doc["q"])
    assert math.isclose(got, doc["kl"], rel_tol=0, abs_tol=numerics["fp32"]["kl_js_golden"])

    def logits_for_prob(p: float) -> torch.Tensor:
        # softmax([a, 0])[0] = p  ⇒ a = log(p/(1-p))
        a = math.log(p / (1 - p))
        return torch.tensor([[a, 0.0]])

    ref = logits_for_prob(doc["p"])
    cand = logits_for_prob(doc["q"])
    metrics = dist_metrics(ref, cand)
    assert math.isclose(got, doc["kl"], rel_tol=0, abs_tol=numerics["fp32"]["kl_js_golden"])
    assert abs(metrics.mean_kl - doc["kl"]) < 1e-6
    assert metrics.mean_js >= 0
    assert 0 <= metrics.top1_acc <= 1
    assert 0 <= metrics.top5_acc <= 1
