"""Energy-aware trigger: one interface, several config-selectable modes (G1, G2).

    reading = trigger.step(x, logits, ledger)   # ledger accumulates FLOPs per stage

`x` is the current batch of features (B, D). Each mode decides whether to FIRE an M2 update this
batch; the FLOP cost of whatever it computed is added to the shared EnergyLedger.

  fixed_mmd    Stage-2 MMD every batch, fire when the sentinel's adaptive threshold trips (== the
               existing loop; the baseline).
  cascade      G1: a cheap O(D) Stage-1 gate every batch; run Stage-2 MMD only when the gate opens.
  budget_ctrl  G2: Stage-2 every batch, but the fire threshold tau is adapted online to track a
               target update rate rho_star (energy budget):  tau <- tau + eta*(rho_hat - rho_star).
  periodic     fire every `period` batches.        random   fire w.p. `p_random`.
  every_batch  always fire (compute ceiling).       no_update never fire (floor).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch

from sentinel.energy import flops_stage1, flops_stage2_mmd
from sentinel.modules.m1_drift_sentinel import mean_softmax_entropy
from sentinel.triggers.adwin import ADWIN

TRIGGER_MODES = ("fixed_mmd", "cascade", "budget_ctrl", "periodic", "random", "every_batch",
                 "no_update", "oracle", "adwin")


@dataclass
class TrigReading:
    fire: bool          # fire an M2 update this batch?
    d: float            # Stage-2 MMD score (0 if Stage-2 not run)
    stage2_ran: bool    # did the expensive MMD run this batch?
    proxy: float        # Stage-1 gate value (cascade only)
    tau: float          # current fire threshold (budget_ctrl)
    rho_hat: float      # realised update fraction over the window (budget_ctrl)


class EnergyTrigger:
    def __init__(self, mode: str, sentinel, feat_dim: int, cfg: dict | None = None, seed: int = 0):
        assert mode in TRIGGER_MODES, mode
        c = cfg or {}
        self.mode = mode
        self.sentinel = sentinel          # DriftSentinel provides the Stage-2 MMD score
        self.D = feat_dim
        # Stage-1 cheap gate (cascade)
        self.ema = None
        self.ema_beta = float(c.get("ema_beta", 0.9))
        self.stage1_variant = c.get("stage1_variant", "l2mean")   # l2mean | entropy_delta
        self.prev_entropy = None
        self.proxy_hist: deque[float] = deque(maxlen=int(c.get("proxy_hist", 200)))
        self.gate_percentile = float(c.get("gate_percentile", 0.5))
        self.warmup = int(c.get("warmup", 20))
        # Budget controller (budget_ctrl)
        self.tau = float(c.get("tau0", 0.6))
        self.eta = float(c.get("eta", 0.05))
        self.rho_star = float(c.get("rho_star", 0.3))
        self.rho_win: deque[float] = deque(maxlen=int(c.get("rho_window", 50)))
        # periodic / random
        self.period = int(c.get("period", 4))
        self.p_random = float(c.get("p_random", 0.3))
        self._gen = torch.Generator(device="cpu").manual_seed(seed)
        self._t = 0
        self.tau_traj: list[float] = []
        self.rho_traj: list[float] = []
        # oracle (R4): fires at a fixed set of global batch indices (== change points), set externally
        self._oracle_fires: set[int] = set()
        # adwin (R4): change detection on a fixed random projection of the batch mean (model-independent)
        if mode == "adwin":
            pgen = torch.Generator(device="cpu").manual_seed(seed + 4242)
            w = torch.randn(feat_dim, generator=pgen)
            self._proj = (w / w.norm())                       # fixed unit projection
            self._adwin = ADWIN(delta=float(c.get("adwin_delta", 0.1)),
                                min_sub=int(c.get("adwin_min_sub", 2)))

    def configure_oracle(self, boundaries, total_batches: int, budget: int) -> None:
        """R4 placement upper bound: fire at the change-points; if budget exceeds them, spread the
        surplus evenly through the segments; if it is smaller, take the earliest change-points."""
        fires = set(int(b) for b in boundaries[:budget])
        extra = budget - len(fires)
        if extra > 0:
            cand = [t for t in range(1, total_batches + 1) if t not in fires]
            if cand:
                stepi = max(1, len(cand) // extra)
                for t in cand[::stepi][:extra]:
                    fires.add(t)
        self._oracle_fires = fires

    # --- Stage-1 cheap proxy: O(D) L2 shift of the batch mean from an EMA centroid ---
    def _stage1(self, x: torch.Tensor, logits) -> float:
        if self.stage1_variant == "entropy_delta" and logits is not None:
            h = mean_softmax_entropy(logits)
            proxy = 0.0 if self.prev_entropy is None else abs(h - self.prev_entropy)
            self.prev_entropy = h
            return float(proxy)
        mean = x.mean(0).detach()
        if self.ema is None:
            self.ema = mean.clone()
            return 0.0
        proxy = float((mean - self.ema).norm())
        self.ema = self.ema_beta * self.ema + (1 - self.ema_beta) * mean
        return proxy

    def _stage2(self, x: torch.Tensor, ledger):
        r = self.sentinel.update(x)
        n = x.shape[0]
        ledger.add_flops("stage2_mmd", flops_stage2_mmd(n, n, self.D))
        return float(r.d), bool(r.is_drift)

    def step(self, x: torch.Tensor, logits, ledger) -> TrigReading:
        self._t += 1
        n = x.shape[0]
        fire, d, stage2, proxy, rho_hat = False, 0.0, False, 0.0, float("nan")

        if self.mode == "no_update":
            pass
        elif self.mode == "oracle":                           # R4: perfect placement at change-points
            fire = self._t in self._oracle_fires
        elif self.mode == "adwin":                            # R4: ADWIN on a model-independent feature proj
            proj = float((x.mean(0).detach().cpu() * self._proj).sum())
            ledger.add_flops("stage1_gate", flops_stage1(self.D, n))
            fire = self._adwin.update(proj)
        elif self.mode == "every_batch":
            fire = True
        elif self.mode == "periodic":
            fire = (self._t % max(1, self.period) == 0)
        elif self.mode == "random":
            fire = bool(torch.rand(1, generator=self._gen).item() < self.p_random)
        elif self.mode == "fixed_mmd":
            d, isd = self._stage2(x, ledger); stage2 = True
            fire = isd
        elif self.mode == "cascade":
            proxy = self._stage1(x, logits)
            ledger.add_flops("stage1_gate", flops_stage1(self.D, n))
            self.proxy_hist.append(proxy)
            if len(self.proxy_hist) >= self.warmup:
                bar = float(torch.tensor(list(self.proxy_hist)).quantile(self.gate_percentile))
            else:
                bar = -1.0                                    # warmup: always open the gate
            if proxy > bar:
                d, isd = self._stage2(x, ledger); stage2 = True
                fire = isd
        elif self.mode == "budget_ctrl":
            d, isd = self._stage2(x, ledger); stage2 = True
            fire = d > self.tau
            self.rho_win.append(1.0 if fire else 0.0)
            rho_hat = float(sum(self.rho_win) / len(self.rho_win))
            self.tau = min(1.0, max(0.0, self.tau + self.eta * (rho_hat - self.rho_star)))
            self.tau_traj.append(self.tau)
            self.rho_traj.append(rho_hat)

        return TrigReading(fire=fire, d=d, stage2_ran=stage2, proxy=proxy, tau=self.tau, rho_hat=rho_hat)
