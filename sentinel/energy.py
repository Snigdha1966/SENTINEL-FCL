"""Energy accounting for the energy-aware trigger (Green-AI paper, G3).

Maps each operation of the continual-learning loop to a FLOP or byte count, then to Joules and
grams-CO2 using documented, config-overridable constants. Everything here is a **FLOP-based ESTIMATE**,
not a wall-plug measurement — see docs/ENERGY.md for every constant and its source.

Op categories: feature extraction (backbone forward), the Stage-1 cheap gate, the Stage-2 MMD detector,
the local M2 update, aggregation, and communicated bytes. The trigger controls the *adaptation* energy
(gate + MMD + update + aggregation + comm); feature extraction is the fixed always-on inference cost and
is reported separately so the trigger's lever is visible.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

# --- default constants (all overridable via config; sources in docs/ENERGY.md) ---
E_FLOP_J = 1.0e-11          # J per FLOP (server/edge accelerator, fp32); ~11 pJ/FLOP for a 3090 Ti (450W/40TFLOPS)
E_BIT_J = 1.0e-7            # J per transmitted bit (~100 nJ/bit, mid-range wireless uplink)
GRID_GCO2_PER_KWH = 475.0  # global-average grid carbon intensity (gCO2/kWh)
BACKBONE_GFLOPS = 0.6      # ResNet-18 forward at 128x128, GFLOPs per frame

# adaptation ops = the trigger's lever; feature_extract is the fixed inference cost
ADAPTATION_OPS = ("stage1_gate", "stage2_mmd", "local_update", "aggregation", "communication")


@dataclass
class EnergyConstants:
    e_flop_j: float = E_FLOP_J
    e_bit_j: float = E_BIT_J
    grid_gco2_per_kwh: float = GRID_GCO2_PER_KWH
    backbone_gflops: float = BACKBONE_GFLOPS


# ---------------- FLOP models (derived from tensor dims; documented in ENERGY.md) ----------------
def flops_stage1(D: int, bs: int) -> float:
    """Cheap O(D) gate: batch feature-mean (bs*D), EMA centroid update (2D), L2 shift (3D)."""
    return float(bs * D + 5 * D)


def flops_stage2_mmd(n: int, m: int, D: int) -> float:
    """RBF-MMD^2 between an n- and m-row window: three cdist blocks (xx, yy, xy) over D dims,
    ~3 FLOPs/element (sub, square, accumulate), plus O(n^2+m^2+nm) kernel exponentials (small)."""
    return float(3 * D * (n * n + m * m + n * m) + 2 * (n * n + m * m + n * m))


def flops_feature_extract(bs: int, backbone_gflops: float = BACKBONE_GFLOPS) -> float:
    """Backbone forward for a batch (fixed, always-on inference cost)."""
    return float(bs * backbone_gflops * 1e9)


def flops_local_update(feat_dim: int, hidden: int, n_classes: int, bs: int, steps: int) -> float:
    """Adapter (feat_dim->hidden->feat_dim residual) + linear head, forward+backward (~3x forward),
    over bs samples and `steps` SGD steps. 2 FLOPs per MAC."""
    fwd_per_sample = 2 * (feat_dim * hidden + hidden * feat_dim + feat_dim * n_classes)
    return float(3 * fwd_per_sample * bs * steps)


def flops_aggregate(n_params: int, n_contrib: int) -> float:
    """Weighted parameter average: n_params multiply-adds per contributing client."""
    return float(2 * n_params * max(1, n_contrib))


def bytes_params(n_params: int, dtype_bytes: int = 4) -> int:
    """Transmitted model-update / prototype payload size."""
    return int(n_params * dtype_bytes)


# ---------------- ledger ----------------
class EnergyLedger:
    """Accumulates Joules per op; converts to gCO2. FLOP-based estimate."""

    def __init__(self, const: EnergyConstants | None = None):
        self.c = const or EnergyConstants()
        self.j = defaultdict(float)     # op -> Joules
        self.counts = defaultdict(int)  # op -> #invocations (for auditing)

    def add_flops(self, op: str, flops: float, n: int = 1) -> None:
        self.j[op] += flops * self.c.e_flop_j
        self.counts[op] += n

    def add_comm_bytes(self, nbytes: int, n: int = 1) -> None:
        self.j["communication"] += nbytes * 8 * self.c.e_bit_j
        self.counts["communication"] += n

    def total_j(self) -> float:
        return float(sum(self.j.values()))

    def adaptation_j(self) -> float:
        """Energy the trigger actually controls (excludes fixed feature extraction)."""
        return float(sum(v for k, v in self.j.items() if k in ADAPTATION_OPS))

    def gco2(self, joules: float | None = None) -> float:
        joules = self.total_j() if joules is None else joules
        return joules / 3.6e6 * self.c.grid_gco2_per_kwh   # J -> kWh (/3.6e6) -> gCO2

    def breakdown_j(self) -> dict:
        return dict(self.j)

    def summary(self) -> dict:
        tot, adp = self.total_j(), self.adaptation_j()
        return {"total_j": tot, "adaptation_j": adp,
                "feature_extract_j": self.j.get("feature_extract", 0.0),
                "total_gco2": self.gco2(tot), "adaptation_gco2": self.gco2(adp),
                "breakdown_j": self.breakdown_j(), "op_counts": dict(self.counts),
                "constants": {"e_flop_j": self.c.e_flop_j, "e_bit_j": self.c.e_bit_j,
                              "grid_gco2_per_kwh": self.c.grid_gco2_per_kwh,
                              "backbone_gflops": self.c.backbone_gflops}}
