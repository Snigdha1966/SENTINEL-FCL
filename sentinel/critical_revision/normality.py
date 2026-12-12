"""Label-free M2 density learning, M3 moment replay and M6 local scoring.

Training API accepts protected sufficient statistics only. The expected diagonal
Gaussian NLL uses first/second moments, so no category or anomaly target is needed.
"""
from __future__ import annotations

import torch
from torch import nn

from .privacy import ProtectedMoments


class MomentMemory:
    def __init__(self, budget=20):
        if budget < 1:
            raise ValueError("memory budget must be positive")
        self.budget = budget
        self.items: list[ProtectedMoments] = []

    def offer(self, value: ProtectedMoments, allow_grow=True):
        if not isinstance(value, ProtectedMoments):
            raise TypeError("memory accepts protected moments only")
        if not self.items:
            self.items.append(value.clone())
            return
        distances = torch.stack([(p.mean - value.mean).square().mean() for p in self.items])
        nearest = int(distances.argmin())
        if allow_grow and len(self.items) < self.budget:
            self.items.append(value.clone())
        else:
            old = self.items[nearest]
            self.items[nearest] = ProtectedMoments(value.key, (old.mean + value.mean) / 2,
                                                   (old.second + value.second) / 2)

    def tensors(self):
        if not self.items:
            raise ValueError("empty memory")
        return torch.stack([p.mean for p in self.items]), torch.stack([p.second for p in self.items])

    def payload(self):
        means, seconds = self.tensors()
        return torch.cat((means, seconds), dim=1).detach().clone()


class NormalityLearner(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mean = nn.Parameter(torch.zeros(dim))
        self.logvar = nn.Parameter(torch.full((dim,), -3.0))

    def expected_nll(self, means, seconds):
        variance = self.logvar.exp()
        residual = (seconds - 2 * means * self.mean + self.mean.square()).clamp_min(0)
        return 0.5 * (residual / variance + self.logvar).mean(dim=-1)

    @torch.no_grad()
    def initialize(self, values: list[ProtectedMoments]):
        means = torch.stack([v.mean for v in values]).mean(0)
        seconds = torch.stack([v.second for v in values]).mean(0)
        self.mean.copy_(means)
        self.logvar.copy_((seconds - means.square()).clamp(1e-4, 1).log())

    def fit_moments(self, value: ProtectedMoments, memory=None, steps=2, lr=0.02,
                    anchor=None, proximal=0.01):
        if not isinstance(value, ProtectedMoments):
            raise TypeError("learning accepts protected moments, never raw frames or labels")
        means, seconds = value.mean[None], value.second[None]
        if memory is not None and memory.items:
            replay_mean, replay_second = memory.tensors()
            means, seconds = torch.cat((means, replay_mean)), torch.cat((seconds, replay_second))
        optimizer = torch.optim.SGD(self.parameters(), lr=lr)
        before = self.vector()
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = self.expected_nll(means, seconds).mean()
            if anchor is not None:
                loss = loss + proximal * (self.vector(detach=False) - anchor).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite normality loss")
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                self.mean.clamp_(-1, 1)
                self.logvar.clamp_(-9.21, 0)
        return {"loss": float(loss.detach()), "parameter_delta_norm": float((self.vector() - before).norm()),
                "optimizer_steps": steps}

    def vector(self, detach=True):
        value = torch.cat((self.mean, self.logvar))
        return value.detach().clone() if detach else value

    @torch.no_grad()
    def load_vector(self, vector):
        dim = self.mean.numel()
        if vector.shape != (2 * dim,) or not torch.isfinite(vector).all():
            raise ValueError("invalid model vector")
        self.mean.copy_(vector[:dim].clamp(-1, 1))
        self.logvar.copy_(vector[dim:].clamp(-9.21, 0))

    @torch.no_grad()
    def score_local(self, query, memory=None):
        # Queries are private LOCAL outputs; they never update learned state.
        density = self.expected_nll(query, query.square())
        if memory is None or not memory.items:
            return density
        means, _ = memory.tensors()
        distances = torch.cdist(query, means).square().topk(min(5, len(means)), largest=False).values.mean(1)
        return density + distances
