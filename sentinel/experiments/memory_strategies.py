"""Pluggable replay-memory strategies for the unified CL harness (Phase 9).

All strategies share one interface so baselines and ablations run through the SAME
training loop with only the memory mechanism swapped (fair, same-budget comparison):

  add(feats, labels, uncertainty, is_drift) -> None
  replay(n) -> (feats, labels) | None
  n_vectors() -> int      # stored real/proto vectors (memory-footprint accounting)

Strategies:
  NoMemory        - naive fine-tuning floor (= SENTINEL replay OFF ablation)
  ReservoirER     - classic Experience Replay, reservoir sampling (real samples)
  UncertaintyBuffer - FCL-Online [7] core: retain by predictive uncertainty (reimpl)
  CentroidMemory  - FedAGC [9] CBRSS core: per-class centroid representatives (reimpl)
  PrototypeMemoryStrategy - SENTINEL M3: compressed, drift-gated, merged prototypes
"""
from __future__ import annotations

import torch

from sentinel.modules.m3_prototype_memory import PrototypeMemory


class NoMemory:
    def add(self, feats, labels, uncertainty=None, is_drift=False): pass
    def replay(self, n): return None
    def n_vectors(self): return 0


class ReservoirER:
    """Experience Replay with reservoir sampling over a fixed budget of real samples."""
    def __init__(self, feat_dim, budget=200, device=None, seed=0):
        self.budget = budget
        self.device = device or torch.device("cpu")
        self.x = torch.empty((0, feat_dim), device=self.device)
        self.y = torch.empty((0,), dtype=torch.long, device=self.device)
        self._seen = 0
        self._gen = torch.Generator(device="cpu").manual_seed(seed)

    def add(self, feats, labels, uncertainty=None, is_drift=False):
        feats = feats.detach().to(self.device); labels = labels.to(self.device)
        b = feats.shape[0]
        # fill phase
        if self.x.shape[0] < self.budget:
            take = min(b, self.budget - self.x.shape[0])
            self.x = torch.cat([self.x, feats[:take]], 0)
            self.y = torch.cat([self.y, labels[:take]], 0)
            self._seen += take
            feats, labels = feats[take:], labels[take:]
            if feats.shape[0] == 0:
                return
        # vectorized reservoir replacement for the rest of the batch
        pos = self._seen + torch.arange(1, feats.shape[0] + 1, device=self.device).float()
        include = torch.rand(feats.shape[0], generator=self._gen, device="cpu").to(self.device) < (self.budget / pos)
        if include.any():
            slots = torch.randint(0, self.budget, (int(include.sum()),),
                                  generator=self._gen, device="cpu").to(self.device)
            self.x[slots] = feats[include]; self.y[slots] = labels[include]
        self._seen += feats.shape[0]

    def replay(self, n):
        if self.x.shape[0] == 0: return None
        idx = torch.randint(0, self.x.shape[0], (n,), device=self.device)
        return self.x[idx].clone(), self.y[idx].clone()

    def n_vectors(self): return int(self.x.shape[0])


class UncertaintyBuffer(ReservoirER):
    """FCL-Online [7] (reimpl): prioritize retaining HIGH-uncertainty samples. On a full
    buffer, a new high-uncertainty sample replaces the stored lowest-uncertainty one."""
    def __init__(self, feat_dim, budget=200, device=None, seed=0):
        super().__init__(feat_dim, budget, device, seed)
        self.u = torch.empty((0,), device=self.device)

    def add(self, feats, labels, uncertainty=None, is_drift=False):
        feats = feats.detach().to(self.device); labels = labels.to(self.device)
        if uncertainty is None:
            uncertainty = torch.ones(feats.shape[0], device=self.device)
        uncertainty = uncertainty.detach().to(self.device)
        # CLASS-BALANCED uncertainty retention (faithful to FCL-Online's class-aware
        # memory): keep the top-uncertainty samples PER class, so replay stays diverse.
        X = torch.cat([self.x, feats], 0)
        Y = torch.cat([self.y, labels], 0)
        U = torch.cat([self.u, uncertainty], 0)
        classes = Y.unique()
        per = max(1, self.budget // max(1, len(classes)))
        keep = []
        for c in classes.tolist():
            idx = torch.nonzero(Y == c, as_tuple=True)[0]
            if idx.numel() > per:
                idx = idx[U[idx].topk(per).indices]
            keep.append(idx)
        keep = torch.cat(keep)
        self.x, self.y, self.u = X[keep], Y[keep], U[keep]


class CentroidMemory:
    """FedAGC [9] CBRSS core (reimpl): keep k running centroids per class as the
    representative memory (centroid-based representative sample selection)."""
    def __init__(self, feat_dim, per_class=4, device=None, seed=0):
        self.per_class = per_class
        self.device = device or torch.device("cpu")
        self.cent = {}   # label -> (k, D) centroids
        self.cnt = {}    # label -> (k,) counts

    def add(self, feats, labels, uncertainty=None, is_drift=False):
        feats = feats.detach().to(self.device); labels = labels.to(self.device)
        for L in labels.unique().tolist():
            xl = feats[labels == L]
            if L not in self.cent:
                init = xl[:self.per_class]
                if init.shape[0] < self.per_class:
                    init = torch.cat([init, xl[:1].repeat(self.per_class - init.shape[0], 1)], 0)
                self.cent[L] = init.clone(); self.cnt[L] = torch.ones(self.per_class, device=self.device)
                continue
            d = torch.cdist(xl, self.cent[L])          # assign to nearest centroid
            a = d.argmin(1)
            for j in range(self.per_class):
                m = a == j
                if m.any():
                    k = int(m.sum())
                    self.cent[L][j] = (self.cent[L][j] * self.cnt[L][j] + xl[m].sum(0)) / (self.cnt[L][j] + k)
                    self.cnt[L][j] += k

    def replay(self, n):
        if not self.cent: return None
        X = torch.cat([c for c in self.cent.values()], 0)
        Y = torch.cat([torch.full((c.shape[0],), L, device=self.device) for L, c in self.cent.items()])
        idx = torch.randint(0, X.shape[0], (n,), device=self.device)
        return X[idx].clone(), Y[idx].clone()

    def n_vectors(self): return sum(c.shape[0] for c in self.cent.values())


class PrototypeMemoryStrategy:
    """SENTINEL M3: compressed, drift-gated, merged prototypes (bounded)."""
    def __init__(self, feat_dim, budget=20, per_concept=2, device=None, seed=0, drift_gate=True):
        self.mem = PrototypeMemory(feat_dim, budget=budget, per_concept=per_concept,
                                   device=device or torch.device("cpu"))
        self.drift_gate = drift_gate
        self._gen = torch.Generator(device=device or torch.device("cpu")).manual_seed(seed)

    def add(self, feats, labels, uncertainty=None, is_drift=False):
        self.mem.update(feats, labels, allow_grow=(is_drift or not self.drift_gate))

    def replay(self, n):
        return self.mem.replay(n, generator=self._gen)

    def n_vectors(self): return len(self.mem)
