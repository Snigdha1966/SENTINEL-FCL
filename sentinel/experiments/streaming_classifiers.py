"""Frozen-feature NCM and streaming LDA controls for the journal revision.

SLDA follows the no-base-initialization equations of Hayes and Kanan's author
implementation (Deep_SLDA/SLDA_Model.py). This is an independent, batched
implementation, not an execution of their original repository. Homogeneous class
blocks are processed with prefix means: the covariance update is algebraically
equivalent to sequential single-sample updates, including the GLOBAL update-count
factor used in the author implementation. No future data is used for prediction.
"""
from __future__ import annotations

import torch


class NearestClassMean:
    def __init__(self, feature_dim: int, n_classes: int, device: torch.device,
                 dtype: torch.dtype = torch.float64):
        self.device = device
        self.dtype = dtype
        self.means = torch.zeros(n_classes, feature_dim, device=device, dtype=dtype)
        self.counts = torch.zeros(n_classes, device=device, dtype=torch.int64)

    @torch.no_grad()
    def update_class_block(self, x: torch.Tensor, label: int) -> None:
        if x.shape[0] == 0:
            return
        x = x.to(device=self.device, dtype=self.dtype)
        previous = self.counts[label].to(self.dtype)
        self.means[label] = (previous * self.means[label] + x.sum(0)) / (previous + len(x))
        self.counts[label] += len(x)

    @torch.no_grad()
    def scores(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(device=self.device, dtype=self.dtype)
        scores = 2 * x @ self.means.T - self.means.square().sum(1)
        return scores.masked_fill(self.counts[None, :] == 0, -torch.inf)

    def persistent_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.means, self.counts))


class StreamingLDA(NearestClassMean):
    def __init__(self, feature_dim: int, n_classes: int, device: torch.device,
                 shrinkage: float = 1e-4, dtype: torch.dtype = torch.float64):
        super().__init__(feature_dim, n_classes, device, dtype)
        if not 0 < shrinkage <= 1:
            raise ValueError("shrinkage must be in (0, 1]")
        self.shrinkage = shrinkage
        self.scatter = torch.zeros(feature_dim, feature_dim, device=device, dtype=dtype)
        self.n_updates = 0
        self._weights = None
        self._bias = None

    @torch.no_grad()
    def update_class_block(self, x: torch.Tensor, label: int) -> None:
        if x.shape[0] == 0:
            return
        x = x.to(device=self.device, dtype=self.dtype)
        local_indices = torch.arange(len(x), device=self.device, dtype=self.dtype)
        class_count = self.counts[label].to(self.dtype)
        previous_sums = x.cumsum(0) - x
        denominators = class_count + local_indices
        previous_means = (
            class_count * self.means[label] + previous_sums
        ) / denominators.clamp_min(1).unsqueeze(1)
        # With zero prior class count, the original mean of the first sample is zero.
        residuals = x - previous_means
        global_counts = local_indices + self.n_updates
        weights = global_counts / (global_counts + 1)
        self.scatter.add_(residuals.T @ (weights.unsqueeze(1) * residuals))
        super().update_class_block(x, label)
        self.n_updates += len(x)
        self._weights = self._bias = None

    @torch.no_grad()
    def scores(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_updates == 0:
            raise RuntimeError("SLDA needs an observed training sample before scoring")
        if self._weights is None:
            covariance = self.scatter / self.n_updates
            regularized = (1 - self.shrinkage) * covariance
            regularized.diagonal().add_(self.shrinkage)
            precision = torch.linalg.pinv(regularized, hermitian=True)
            self._weights = precision @ self.means.T
            self._bias = (self.means.T * self._weights).sum(0) / 2
        scores = x.to(device=self.device, dtype=self.dtype) @ self._weights - self._bias
        return scores.masked_fill(self.counts[None, :] == 0, -torch.inf)

    def persistent_bytes(self) -> int:
        total = super().persistent_bytes() + self.scatter.numel() * self.scatter.element_size()
        for t in (self._weights, self._bias):
            if t is not None:
                total += t.numel() * t.element_size()
        return total
