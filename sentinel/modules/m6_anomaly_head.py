"""M6 - Continual Anomaly Head (application).  Objective O5 / Gap G5.

Unsupervised, CLAP-style [14] anomaly head on the frozen backbone: normality is
modelled by a bounded memory bank of NORMAL feature vectors (no anomaly labels used
in training). Anomaly score of a frame = mean distance to its k nearest normal
memory vectors (SPADE/PatchCore-style, on frozen features).

Made CONTINUAL via M3-style replay/retention: normal frames arrive as a single-pass
stream and the bank is kept bounded. `reservoir` retention keeps a representative
sample of ALL normal concepts seen (the replay analogue); `recent` (FIFO) forgets
early normals -> the ablation that shows why retention matters.
"""
from __future__ import annotations

import torch


class ContinualAnomalyHead:
    def __init__(self, feat_dim: int, memory_size: int = 2000, k: int = 5,
                 mode: str = "reservoir", device: torch.device | None = None, seed: int = 0):
        self.feat_dim = feat_dim
        self.memory_size = memory_size
        self.k = k
        self.mode = mode
        self.device = device or torch.device("cpu")
        self.bank = torch.empty((0, feat_dim), device=self.device)
        self._seen = 0
        self._gen = torch.Generator(device="cpu").manual_seed(seed)

    def __len__(self) -> int:
        return self.bank.shape[0]

    def fit_stream(self, features: torch.Tensor) -> None:
        """Ingest normal features (N, D) in stream order, keeping the bank bounded."""
        features = features.detach().to(self.device)
        for i in range(features.shape[0]):
            self._add(features[i])

    def _add(self, vec: torch.Tensor) -> None:
        self._seen += 1
        if self.bank.shape[0] < self.memory_size:
            self.bank = torch.cat([self.bank, vec.view(1, -1)], 0)
            return
        if self.mode == "recent":
            self.bank = torch.cat([self.bank[1:], vec.view(1, -1)], 0)  # FIFO
        elif self.mode == "reservoir":
            j = int(torch.randint(0, self._seen, (1,), generator=self._gen))
            if j < self.memory_size:
                self.bank[j] = vec
        else:
            raise ValueError(f"unknown mode {self.mode}")

    def fit_offline(self, features: torch.Tensor) -> None:
        """Upper bound: keep a uniform coreset of all normal features."""
        features = features.detach().to(self.device)
        if features.shape[0] <= self.memory_size:
            self.bank = features.clone()
        else:
            idx = torch.randperm(features.shape[0], generator=self._gen)[: self.memory_size]
            self.bank = features[idx].clone()
        self._seen = features.shape[0]

    @torch.no_grad()
    def score(self, features: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
        """Anomaly score per row = mean distance to k nearest normal memory vectors."""
        features = features.to(self.device)
        k = min(self.k, self.bank.shape[0])
        out = []
        for s in range(0, features.shape[0], chunk):
            d = torch.cdist(features[s:s + chunk], self.bank)
            out.append(d.topk(k, largest=False).values.mean(1))
        return torch.cat(out).cpu()
