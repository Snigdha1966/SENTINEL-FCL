"""Federated server: weighted parameter aggregation (FedAvg and generalizations).

`aggregate` takes (params, weight) pairs and returns the weighted mean per tensor.
Phase 5 uses sample-count weights (plain FedAvg). Phase 6 (M4 drift-aware async)
reuses the same primitive with staleness x drift weights and per-cluster models.
"""
from __future__ import annotations

import torch

from sentinel.federation.client import FederatedClient, get_parameters, set_parameters
from sentinel.modules.m2_online_learner import OnlineLearner


def aggregate(results: list[tuple[list[torch.Tensor], float]]) -> list[torch.Tensor]:
    """Weighted mean of parameter lists. results = [(params, weight), ...]."""
    total = sum(w for _, w in results)
    if total <= 0:
        raise ValueError("aggregate: total weight must be positive")
    n_tensors = len(results[0][0])
    agg = []
    for t in range(n_tensors):
        acc = sum(params[t] * w for params, w in results) / total
        agg.append(acc)
    return agg


class FedAvgServer:
    def __init__(self, feat_dim: int, n_classes: int, device: torch.device, use_adapter: bool = True):
        self.global_model = OnlineLearner(feat_dim, n_classes, use_adapter=use_adapter).to(device)
        self.device = device
        self.history: list[dict] = []

    def parameters(self) -> list[torch.Tensor]:
        return get_parameters(self.global_model)

    def fit_round(self, clients: list[FederatedClient], sample_weight: bool = True) -> dict:
        g = self.parameters()
        results = []
        stats = []
        for c in clients:
            params, n, info = c.fit(g)
            w = float(n) if sample_weight else 1.0
            results.append((params, w))
            stats.append({"cid": c.cid, "n": n, **info})
        set_parameters(self.global_model, aggregate(results))
        return {"stats": stats}

    @torch.no_grad()
    def evaluate(self, any_client: FederatedClient, rows_test: torch.Tensor) -> float:
        return any_client.evaluate(rows_test, params=self.parameters())
