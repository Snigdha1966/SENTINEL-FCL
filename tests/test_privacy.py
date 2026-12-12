"""Tests for privacy metrics (CPU-only)."""
import math

import pytest

from sentinel.eval.privacy import gaussian_epsilon, membership_inference_auc


def test_gaussian_epsilon_monotonic():
    assert gaussian_epsilon(0.0) == float("inf")           # no noise -> no privacy
    e_small = gaussian_epsilon(0.1)
    e_large = gaussian_epsilon(1.0)
    assert e_small > e_large > 0                            # more noise -> smaller epsilon


def test_gaussian_epsilon_value():
    # eps = sqrt(2 ln(1.25/delta)) / sigma
    got = gaussian_epsilon(1.0, delta=1e-5, sensitivity=1.0)
    want = math.sqrt(2 * math.log(1.25 / 1e-5))
    assert got == pytest.approx(want)


def test_mia_perfect_separation():
    m = membership_inference_auc(member_scores=[0.9, 0.95, 0.99], nonmember_scores=[0.1, 0.2, 0.3])
    assert m["auc_effective"] == pytest.approx(1.0)
    assert m["advantage"] == pytest.approx(1.0)


def test_mia_chance():
    m = membership_inference_auc(member_scores=[0.5, 0.6], nonmember_scores=[0.5, 0.6])
    assert m["auc_effective"] == pytest.approx(0.5)
    assert m["advantage"] == pytest.approx(0.0)
