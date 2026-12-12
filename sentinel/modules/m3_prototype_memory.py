"""M3 - Bounded labeled prototype memory. Compression alone is not DP.

Stores compressed class/scene feature prototypes (not pixels, not GANs). A new slot
is allocated only when M1 flags a genuinely new concept (drift) or a class is seen
for the first time; redundant prototypes (same label, too close) are merged, and a
fixed budget bounds memory. Prototypes are replayed alongside new data to resist
temporal forgetting.

Prototypes live in the frozen-feature space (backbone outputs), so they remain valid
inputs as M2's adapter/head continue to train.
"""
from __future__ import annotations

import torch


class PrototypeMemory:
    def __init__(
        self,
        feat_dim: int,
        budget: int = 20,
        per_concept: int = 2,
        novelty_dist: float = 8.0,
        merge_dist: float = 2.0,
        replay_noise: float = 0.1,
        device: torch.device | None = None,
    ):
        self.feat_dim = feat_dim
        if budget < 1 or per_concept < 1:
            raise ValueError("prototype budget and per-category cap must be positive")
        self.budget = budget
        self.per_concept = per_concept
        self.novelty_dist = novelty_dist
        self.merge_dist = merge_dist
        self.replay_noise = replay_noise
        self.device = device or torch.device("cpu")
        self.P = torch.empty((0, feat_dim), device=self.device)   # prototype vectors
        self.label = torch.empty((0,), dtype=torch.long, device=self.device)
        self.count = torch.empty((0,), dtype=torch.float, device=self.device)
        self.n_grow_events = 0
        self.n_merge_events = 0
        self.n_eviction_events = 0

    def __len__(self) -> int:
        return self.P.shape[0]

    def _add(self, vec: torch.Tensor, lab: int, n: float) -> None:
        self.P = torch.cat([self.P, vec.view(1, -1)], dim=0)
        self.label = torch.cat([self.label, torch.tensor([lab], device=self.device)])
        self.count = torch.cat([self.count, torch.tensor([float(n)], device=self.device)])
        self.n_grow_events += 1

    def update(self, feats: torch.Tensor, labels: torch.Tensor, allow_grow: bool) -> None:
        """Update prototypes from a batch. Growth (new slots) is gated by `allow_grow`
        (driven by M1's drift flag); first-ever sighting of a class always adds one."""
        feats = feats.detach().to(self.device)
        labels = labels.to(self.device)
        for L in labels.unique().tolist():
            m = labels == L
            mean_L = feats[m].mean(0)
            n_L = float(m.sum())
            idx = torch.nonzero(self.label == L, as_tuple=True)[0]
            if idx.numel() == 0:
                self._add(mean_L, L, n_L)  # first time we ever see this class
                continue
            dists = torch.cdist(mean_L.view(1, -1), self.P[idx]).view(-1)
            j = int(idx[int(dists.argmin())])
            nearest = float(dists.min())
            if allow_grow and idx.numel() < self.per_concept and nearest > self.novelty_dist:
                self._add(mean_L, L, n_L)  # genuinely new mode of this concept
            else:
                c = self.count[j]
                self.P[j] = (self.P[j] * c + mean_L * n_L) / (c + n_L)
                self.count[j] = c + n_L
        self._merge_redundant()
        self._enforce_budget()

    def _merge_redundant(self) -> None:
        # merge same-label prototype pairs closer than merge_dist
        changed = True
        while changed and len(self) > 1:
            changed = False
            D = torch.cdist(self.P, self.P)
            same = self.label.view(-1, 1) == self.label.view(1, -1)
            D = D + torch.where(same, torch.zeros_like(D), torch.full_like(D, 1e9))
            D.fill_diagonal_(1e9)
            m = D.min()
            if float(m) < self.merge_dist:
                i, j = [int(v) for v in (D == m).nonzero()[0]]
                self._merge_pair(i, j)
                changed = True

    def _merge_pair(self, i: int, j: int) -> None:
        ci, cj = self.count[i], self.count[j]
        self.P[i] = (self.P[i] * ci + self.P[j] * cj) / (ci + cj)
        self.count[i] = ci + cj
        keep = [k for k in range(len(self)) if k != j]
        self.P, self.label, self.count = self.P[keep], self.label[keep], self.count[keep]
        self.n_merge_events += 1

    def _enforce_budget(self) -> None:
        while len(self) > self.budget:
            D = torch.cdist(self.P, self.P)
            same = self.label[:, None] == self.label[None, :]
            same.fill_diagonal_(False)
            D.masked_fill_(~same, float("inf"))
            if torch.isfinite(D.min()):
                i, j = [int(v) for v in (D == D.min()).nonzero()[0]]
                self._merge_pair(i, j)
            else:
                # When distinct categories exceed slots, retaining every category
                # is impossible. Evict the least-supported slot (oldest on ties),
                # rather than mixing two category means and keeping one wrong label.
                remove = int(self.count.argmin())
                keep = torch.arange(len(self), device=self.device) != remove
                self.P, self.label, self.count = self.P[keep], self.label[keep], self.count[keep]
                self.n_eviction_events += 1

    @torch.no_grad()
    def replay(self, n: int, generator: torch.Generator | None = None):
        """Return (features, labels) sampled from prototypes (+ small Gaussian noise)."""
        if len(self) == 0 or n <= 0:
            return None
        sel = torch.randint(0, len(self), (n,), device=self.device, generator=generator)
        feats = self.P[sel].clone()
        if self.replay_noise > 0:
            feats = feats + self.replay_noise * torch.randn(feats.shape, device=self.device, generator=generator)
        return feats, self.label[sel].clone()
