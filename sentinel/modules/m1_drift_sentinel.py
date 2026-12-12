"""M1 - Drift Sentinel (on-device).  Objective O2 / Gap G3.

A sliding window over the embedding stream produces a single bounded drift score d in [0,1].
CANONICAL d = the **two-window RBF-MMD** feature-distribution distance between the current
window and the previous window (`ref_mode="previous"`) -- empirically the strongest detector
(synthetic-drift F1 0.939; see docs/DESIGN_DECISIONS.md DD-1). Two proposed alternatives are
implemented but demoted to config-gated ABLATIONS because they detect worse:
  - `ref_mode="prototypes"`: distance to the nearest M3 prototype (couples M1<->M3; F1 0.486);
  - `ent_weight>0`: convex-mix a prediction-entropy term into d (FCL-Online [7]; dilutes MMD).
A running-quantile adaptive threshold decides when d is "high". M1's OWN egress is only
this scalar (optionally DP-noised, or as a DP-noised event bit) -- raw frames and
embeddings never leave the device. NOTE: this is not the whole system's egress; M3/M4
separately transmit DP-protected model updates / compressed prototypes by design. The
honest system claim is "raw frames & embeddings never leave; only DP-protected
updates/prototypes and a DP-noised drift bit are transmitted," not "only d leaves."

d is the single control signal of the closed loop: it triggers M2, gates M4's
aggregation weight, controls M3 growth, and feeds M5's explanations.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import torch


def rbf_mmd2(x: torch.Tensor, y: torch.Tensor, gamma: float | None = None) -> torch.Tensor:
    """Biased RBF-kernel MMD^2 between point sets x (n,d) and y (m,d).

    gamma defaults to the median-heuristic bandwidth on the pooled pairwise
    squared distances. Returns a non-negative scalar tensor.
    """
    xx = torch.cdist(x, x).pow(2)
    yy = torch.cdist(y, y).pow(2)
    xy = torch.cdist(x, y).pow(2)
    if gamma is None:
        med = xy.median()
        gamma = 1.0 / (med + 1e-8)
    k_xx = torch.exp(-gamma * xx).mean()
    k_yy = torch.exp(-gamma * yy).mean()
    k_xy = torch.exp(-gamma * xy).mean()
    return (k_xx + k_yy - 2 * k_xy).clamp_min(0.0)


def mean_softmax_entropy(logits: torch.Tensor) -> float:
    """Mean prediction entropy over a batch, normalized to [0,1] by log(C)."""
    p = torch.softmax(logits, dim=1)
    ent = -(p * (p + 1e-12).log()).sum(dim=1)
    return float((ent / math.log(p.shape[1])).mean())


@dataclass
class DriftReading:
    d: float           # bounded drift score in [0,1]
    is_drift: bool     # d exceeded the adaptive threshold
    threshold: float   # current adaptive threshold
    raw: float         # raw fused statistic (pre-squash)
    dp_d: float        # d after optional DP noise (what "leaves" the device)


class DriftSentinel:
    """Streaming drift detector producing a bounded score d and a drift event flag."""

    def __init__(
        self,
        ref_size: int = 512,
        quantile: float = 0.95,
        hist_len: int = 200,
        warmup: int = 20,
        ent_weight: float = 0.0,
        min_threshold: float = 0.5,
        ref_mode: str = "previous",
        adapt_reference: bool = True,
        min_gap: int = 0,
        dp_sigma: float = 0.0,
        detect_on_dp: bool = False,
        seed: int = 0,
    ):
        self.ref_size = ref_size
        self.quantile = quantile
        self.warmup = warmup
        self.ent_weight = ent_weight
        self.min_threshold = min_threshold
        # "previous": compare each window to the immediately preceding one (robust
        #             two-window test; self-resets every step). "adaptive": keep a
        #             reference that only updates on a confirmed drift.
        self.ref_mode = ref_mode
        self.adapt_reference = adapt_reference
        self.min_gap = min_gap  # refractory: suppress re-fires within this many windows
        self.dp_sigma = dp_sigma
        # decide drift on the DP-noised scalar (what a downstream/server consumer sees)
        self.detect_on_dp = detect_on_dp
        self._gen = torch.Generator(device="cpu").manual_seed(seed)
        self._last_fire = -(10**9)

        self.reference: torch.Tensor | None = None
        self._gamma: float | None = None
        self.d_hist: deque[float] = deque(maxlen=hist_len)
        self._raw_hist: deque[float] = deque(maxlen=hist_len)
        self.n_updates = 0

    def _set_reference(self, window: torch.Tensor) -> None:
        """Adopt `window` as the reference and FREEZE the RBF bandwidth from its own
        within-set median pairwise distance. A fixed bandwidth keeps MMD sensitive to
        out-of-distribution windows (the median heuristic per-call would self-normalize
        the shift away)."""
        self.reference = window.detach()
        with torch.no_grad():
            d2 = torch.cdist(self.reference, self.reference).pow(2)
            med = d2.median()
        self._gamma = float(1.0 / (med + 1e-8))

    # --- bounded transform: robust z-score (median/MAD) -> logistic in (0,1) ---
    def _bounded(self, raw: float) -> float:
        self._raw_hist.append(raw)
        if len(self._raw_hist) < 5:
            return 0.0
        vals = torch.tensor(list(self._raw_hist))
        med = vals.median()
        mad = (vals - med).abs().median() + 1e-8
        z = (raw - med) / (1.4826 * mad)  # 0-dim tensor
        return float(torch.sigmoid(z))

    def _threshold(self) -> float:
        if len(self.d_hist) < self.warmup:
            return self.min_threshold
        q = torch.tensor(list(self.d_hist)).quantile(self.quantile)
        return max(self.min_threshold, float(q))

    def update(self, window: torch.Tensor, logits: torch.Tensor | None = None,
               prototypes: torch.Tensor | None = None) -> DriftReading:
        """Ingest the current window of embeddings (n, d); return a DriftReading.

        Two label-free feature-distance signals are supported by `ref_mode`:
          - "previous"/"adaptive": RBF-MMD to a reference WINDOW (two-window test);
          - "prototypes": mean nearest-M3-prototype distance to `prototypes` (the
            framework's "distance to the prototypes already held in memory"), which
            couples M1 to M3. Pass the current M3 bank each step.
        The prediction-entropy signal (from `logits`) is fused when ent_weight>0.
        """
        self.n_updates += 1

        # --- raw feature-distance signal ---
        if self.ref_mode == "prototypes":
            if prototypes is None or prototypes.shape[0] == 0:
                self.d_hist.append(0.0)  # no prototypes yet -> no drift signal
                return DriftReading(d=0.0, is_drift=False, threshold=self.min_threshold, raw=0.0, dp_d=0.0)
            raw = float(torch.cdist(window, prototypes).min(dim=1).values.mean())  # nearest-prototype dist
        else:
            if self.reference is None:
                self._set_reference(window)
                return DriftReading(d=0.0, is_drift=False, threshold=self.min_threshold, raw=0.0, dp_d=0.0)
            raw = float(rbf_mmd2(window, self.reference, gamma=self._gamma))

        # --- fuse the two label-free signals into a single bounded d in [0,1] ---
        # bound the feature-distance first (scale-free), then convex-mix with the
        # already-bounded prediction entropy; ent_weight in [0,1] sets entropy's share.
        d_dist = self._bounded(raw)
        if logits is not None and self.ent_weight > 0:
            d = (1.0 - self.ent_weight) * d_dist + self.ent_weight * mean_softmax_entropy(logits)
        else:
            d = d_dist

        dp_d = d
        if self.dp_sigma > 0:  # Gaussian DP noise on the scalar that leaves the device
            noise = torch.normal(0.0, self.dp_sigma, size=(1,), generator=self._gen).item()
            dp_d = float(min(1.0, max(0.0, d + noise)))

        thr = self._threshold()
        decision = dp_d if self.detect_on_dp else d
        refractory = (self.n_updates - self._last_fire) <= self.min_gap
        is_drift = (decision > thr) and (self.n_updates > self.warmup) and not refractory
        self.d_hist.append(d)

        if is_drift:
            self._last_fire = self.n_updates

        # reference sliding only for the window-based modes; in "prototypes" mode M3 owns the bank
        if self.ref_mode == "previous":
            self._set_reference(window)
        elif self.ref_mode == "adaptive" and is_drift and self.adapt_reference:
            self._set_reference(window)

        return DriftReading(d=d, is_drift=is_drift, threshold=thr, raw=raw, dp_d=dp_d)
