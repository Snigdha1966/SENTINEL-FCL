"""Tests for event-bit randomized response (Phase 7A')."""
import math

import pytest
import torch

from sentinel.eval.privacy import randomized_response, rr_truth_prob


def test_rr_truth_prob():
    assert rr_truth_prob(float("inf")) == 1.0
    assert rr_truth_prob(0.0) == pytest.approx(0.5)
    e = math.exp(1.0)
    assert rr_truth_prob(1.0) == pytest.approx(e / (1 + e))


def test_rr_no_noise_preserves_bits():
    bits = torch.tensor([0, 1, 1, 0, 1])
    out = randomized_response(bits, float("inf"))
    assert torch.equal(out, bits)


def test_rr_flip_rate_matches_epsilon():
    torch.manual_seed(0)
    bits = torch.zeros(20000, dtype=torch.int64)
    g = torch.Generator().manual_seed(0)
    out = randomized_response(bits, 1.0, generator=g)
    flip_rate = float(out.float().mean())
    assert flip_rate == pytest.approx(1 - rr_truth_prob(1.0), abs=0.02)
