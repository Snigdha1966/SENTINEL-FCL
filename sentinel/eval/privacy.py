"""Privacy metrics (Phase 7): DP epsilon for the drift scalar + membership inference.

The drift score d in [0,1] is released under the Gaussian mechanism with per-release
sensitivity Delta=1 (one window fully changes a bounded score). For (eps, delta)-DP:

    eps = Delta * sqrt(2 ln(1.25/delta)) / sigma     (Dwork & Roth, Gaussian mechanism)

DP-SGD epsilon is instead obtained from Opacus' RDP accountant (composition over steps).
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import roc_auc_score


def gaussian_epsilon(sigma: float, delta: float = 1e-5, sensitivity: float = 1.0) -> float:
    """Per-release (eps, delta)-DP epsilon for the Gaussian mechanism."""
    if sigma <= 0:
        return float("inf")
    return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / sigma


def rr_truth_prob(epsilon: float) -> float:
    """Binary randomized response: probability of reporting the TRUE bit for eps-LDP.
    p = e^eps / (1 + e^eps); eps=inf -> p=1 (no noise)."""
    if math.isinf(epsilon):
        return 1.0
    e = math.exp(epsilon)
    return e / (1.0 + e)


def randomized_response(bits, epsilon, generator=None):
    """Apply eps-LDP binary randomized response to a 0/1 tensor: keep the true bit
    with prob p=rr_truth_prob(eps), else flip it. Sensitivity = 1 bit."""
    import torch

    p = rr_truth_prob(epsilon)
    bits = bits.to(torch.float32)
    keep = (torch.rand(bits.shape, generator=generator) < p).to(torch.float32)
    flipped = 1.0 - bits
    return (keep * bits + (1.0 - keep) * flipped).to(torch.int64)


def membership_inference_auc(member_scores, nonmember_scores) -> dict:
    """Loss/confidence-threshold MIA. `*_scores` should be HIGHER for members
    (e.g. confidence of the true class). Returns attack AUC and advantage (2*AUC-1)."""
    member_scores = np.asarray(member_scores, dtype=float)
    nonmember_scores = np.asarray(nonmember_scores, dtype=float)
    y = np.concatenate([np.ones(len(member_scores)), np.zeros(len(nonmember_scores))])
    s = np.concatenate([member_scores, nonmember_scores])
    auc = float(roc_auc_score(y, s))
    # symmetric AUC: an attacker can flip the rule, so effective AUC = max(auc, 1-auc)
    eff = max(auc, 1.0 - auc)
    return {"auc": auc, "auc_effective": eff, "advantage": 2.0 * eff - 1.0}
