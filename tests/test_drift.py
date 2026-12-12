"""Tests for M1 drift primitives + detection scoring (CPU-only)."""
import math

import pytest
import torch

from sentinel.eval.drift import evaluate_drift_detection
from sentinel.modules.m1_drift_sentinel import DriftSentinel, mean_softmax_entropy, rbf_mmd2


def test_mmd_larger_for_shifted_distribution():
    torch.manual_seed(0)
    x = torch.randn(64, 16)
    y = torch.randn(64, 16)          # same distribution
    z = torch.randn(64, 16) + 5.0    # shifted
    assert rbf_mmd2(x, z) > rbf_mmd2(x, y)
    assert float(rbf_mmd2(x, x)) == pytest.approx(0.0, abs=1e-5)


def test_entropy_bounds():
    peaked = torch.tensor([[10.0, -10.0, -10.0]])
    uniform = torch.zeros(1, 3)
    assert mean_softmax_entropy(peaked) < 0.05
    assert mean_softmax_entropy(uniform) == pytest.approx(1.0, abs=1e-4)


def test_detection_perfect_with_latency():
    score = evaluate_drift_detection(detected_steps=[5, 6, 10], true_change_points=[4, 10], tol=2)
    assert score.tp == 2 and score.fp == 0 and score.fn == 0
    assert score.f1 == pytest.approx(1.0)
    assert score.mean_latency == pytest.approx(0.5)  # (1 + 0) / 2


def test_detection_false_positives():
    score = evaluate_drift_detection(detected_steps=[0, 7], true_change_points=[4], tol=2)
    assert score.tp == 0 and score.fp == 2 and score.fn == 1
    assert score.f1 == 0.0


def test_sentinel_fires_on_abrupt_shift():
    torch.manual_seed(0)
    s = DriftSentinel(warmup=5, min_threshold=0.5, quantile=0.9, adapt_reference=False)
    fired = []
    # 30 windows from concept A, then 30 from a clearly different concept B
    for t in range(60):
        base = 0.0 if t < 30 else 8.0
        w = torch.randn(128, 32) + base
        r = s.update(w)
        fired.append(r.is_drift)
    # at least one drift flagged in the first few windows after the shift at t=30
    assert any(fired[30:36])
