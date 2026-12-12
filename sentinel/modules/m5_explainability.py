"""M5 - Explainability Layer (XAI).  Objective O5 / Gap G5.

Turns M1-M4/M6 internals into operator-facing output:
  - saliency / concept-activation maps (Captum) over an input frame that explain an
    anomaly or a class decision -> WHERE in the frame drove it;
  - drift heatmaps: the temporal drift-score / anomaly-score trace vs ground truth;
  - adaptation attribution: which client moved the global model during aggregation.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from sentinel.modules.m1_drift_sentinel import DriftSentinel


def drift_score_series(emb_ordered: torch.Tensor, window: int = 16, seed: int = 0,
                       min_threshold: float = 0.6, min_gap: int = 1):
    """Per-frame M1 drift score d over a TIME-ORDERED embedding stream.

    Runs the real DriftSentinel (two-window RBF-MMD) over consecutive non-overlapping
    windows of `window` frames and expands each window's d across its frames, so the
    returned series is the loop's actual control signal d(t) -- NOT an anomaly score.
    Returns (d_series, thr_series, fire_idx): per-frame d in [0,1], per-frame adaptive
    threshold, and the frame indices where d crossed it (a drift event fired).
    """
    n = emb_ordered.shape[0]
    d_series = np.zeros(n, dtype=np.float32)
    thr_series = np.full(n, min_threshold, dtype=np.float32)
    fire_idx: list[int] = []
    s = DriftSentinel(ref_mode="previous", warmup=3, min_threshold=min_threshold,
                      min_gap=min_gap, seed=seed)
    for start in range(0, n, window):
        w = emb_ordered[start:start + window]
        if w.shape[0] < 2:                       # MMD needs >= 2 points
            continue
        r = s.update(w)
        end = start + w.shape[0]
        d_series[start:end] = r.d
        thr_series[start:end] = r.threshold
        if r.is_drift:
            fire_idx.append(start + w.shape[0] // 2)
    return d_series, thr_series, fire_idx


class SoftMinAnomalyScorer(nn.Module):
    """Differentiable anomaly score: backbone(pixels) -> soft-min distance to the
    normal memory bank. Smooth (softmin) so Captum can attribute it to input pixels."""

    def __init__(self, backbone: nn.Module, bank: torch.Tensor, temperature: float = 1.0,
                 normalize: bool = True):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("bank", bank)
        self.temperature = temperature
        self.normalize = normalize

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)                      # (B, D)
        if self.normalize:
            feat = feat / (feat.norm(dim=1, keepdim=True) + 1e-8)
        d = torch.cdist(feat, self.bank)             # (B, M)
        # soft-min over memory: -T * logsumexp(-d/T) approximates min distance
        return -self.temperature * torch.logsumexp(-d / self.temperature, dim=1)


def saliency_map(scorer: nn.Module, image: torch.Tensor, method: str = "ig", steps: int = 32):
    """Attribute the (scalar) anomaly/class score to input pixels. Returns a (H, W)
    normalized saliency map. `image` is (1, C, H, W). Uses Captum."""
    image = image.clone().requires_grad_(True)
    if method == "ig":
        from captum.attr import IntegratedGradients
        attr = IntegratedGradients(scorer).attribute(image, n_steps=steps)
    else:
        from captum.attr import Saliency
        attr = Saliency(scorer).attribute(image)
    sal = attr.detach().abs().sum(1).squeeze(0)      # (H, W)
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
    return sal.cpu()


def saliency_in_mask_fraction(saliency: torch.Tensor, mask: torch.Tensor) -> float:
    """Pointing-game-style sanity check: fraction of saliency mass inside the GT mask."""
    m = mask.to(saliency.dtype)
    total = float(saliency.sum()) + 1e-8
    return float((saliency * m).sum()) / total


def adaptation_attribution(client_params, global_before, global_after, weights=None):
    """Attribute the global update to clients: contribution_k = cos(delta_k, global_delta).

    client_params: list of each client's post-local params (list of tensors).
    Returns per-client {cid, weight, cosine, projection} sorted by |projection|.
    """
    def _flat(ps):
        return torch.cat([p.reshape(-1) for p in ps])

    gb, ga = _flat(global_before), _flat(global_after)
    gd = ga - gb
    gd_norm = gd.norm() + 1e-8
    weights = weights or [1.0] * len(client_params)
    out = []
    for cid, cp in enumerate(client_params):
        dk = _flat(cp) - gb
        cos = float(torch.dot(dk, gd) / ((dk.norm() + 1e-8) * gd_norm))
        proj = float(torch.dot(dk, gd) / gd_norm) * weights[cid]
        out.append({"cid": cid, "weight": float(weights[cid]), "cosine": cos, "projection": proj})
    out.sort(key=lambda r: -abs(r["projection"]))
    return out
