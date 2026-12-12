"""Federated client (simulated camera).

Holds a local OnlineLearner and a local temporal stream (a partition of the data).
Flower-compatible surface (get/set parameters, fit, evaluate); we run our own
in-process simulator (sentinel/federation/server.py) instead of Flower's Ray-based
engine so that Phase 6's drift-aware ASYNC aggregation can be expressed directly.
"""
from __future__ import annotations

import torch

from sentinel.modules.m1_drift_sentinel import DriftSentinel
from sentinel.modules.m2_online_learner import OnlineLearner, online_update, predict


def get_parameters(model: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def set_parameters(model: torch.nn.Module, params: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for p, new in zip(model.parameters(), params):
            p.copy_(new.to(p.device))


class FederatedClient:
    def __init__(
        self,
        cid: int,
        feat_dim: int,
        n_classes: int,
        rows: torch.Tensor,
        emb: torch.Tensor,
        labels: torch.Tensor,
        device: torch.device,
        lr: float = 1e-2,
        momentum: float = 0.9,
        batch_size: int = 64,
        local_epochs: int = 1,
        sgd_steps: int = 1,
        use_adapter: bool = True,
        track_drift: bool = False,
        drift_min_threshold: float = 0.6,
        drift_min_gap: int = 3,
        seed: int = 0,
    ):
        self.cid = cid
        self.rows = rows
        self.emb = emb
        self.labels = labels
        self.device = device
        self.lr = lr
        self.momentum = momentum
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.sgd_steps = sgd_steps
        self.model = OnlineLearner(feat_dim, n_classes, use_adapter=use_adapter).to(device)
        self._gen = torch.Generator(device=device).manual_seed(seed + cid)
        # Faithful drift trigger: a genuine event needs d above a floor (min_threshold) and is
        # refractory-gated (min_gap) so the adaptive quantile can't false-fire on a stationary
        # stream. Without these, ~5% of stationary batches trip the trigger (quantile noise).
        self.sentinel = (
            DriftSentinel(ref_mode="previous", min_threshold=drift_min_threshold,
                          min_gap=drift_min_gap, seed=seed + cid)
            if track_drift else None
        )
        self.last_drift = 0.0

    def n_examples(self) -> int:
        return int(len(self.rows))

    def fit(
        self, global_params: list[torch.Tensor], rows: torch.Tensor | None = None
    ) -> tuple[list[torch.Tensor], int, dict]:
        set_parameters(self.model, global_params)
        opt = torch.optim.SGD(self.model.parameters(), lr=self.lr, momentum=self.momentum)
        train_rows = self.rows if rows is None else rows
        drift_hits = 0
        d_max = 0.0
        for _ in range(self.local_epochs):
            perm = train_rows[torch.randperm(len(train_rows), generator=self._gen, device=self.device)]
            for s in range(0, len(perm), self.batch_size):
                sel = perm[s : s + self.batch_size]
                x, y = self.emb[sel], self.labels[sel]
                if self.sentinel is not None:
                    r = self.sentinel.update(x)
                    self.last_drift = r.d
                    d_max = max(d_max, r.d)          # peak M1 drift this round (for M4 weighting)
                    drift_hits += int(r.is_drift)
                online_update(self.model, opt, x, y, steps=self.sgd_steps)
        # info["d"] = the client's peak M1 drift score this round (coupling b: weights M4)
        return get_parameters(self.model), int(len(train_rows)), {"drift_hits": drift_hits, "d": d_max}

    @torch.no_grad()
    def evaluate(self, rows_test: torch.Tensor, params: list[torch.Tensor] | None = None, batch=4096) -> float:
        if params is not None:
            set_parameters(self.model, params)
        self.model.eval()
        correct = 0
        for s in range(0, len(rows_test), batch):
            sel = rows_test[s : s + batch]
            correct += int((self.model(self.emb[sel]).argmax(1) == self.labels[sel]).sum())
        return correct / len(rows_test) if len(rows_test) else float("nan")
