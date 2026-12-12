"""M2 - Event-Triggered Online Learner.  Objective O1 / Gap G1.

Frozen backbone (features are pre-cached) + a trainable lightweight adapter and a
linear head. Learning is single-pass over the stream. In this Phase-2 baseline the
update fires on every batch (naive online fine-tuning = the accuracy/forgetting
floor); from Phase 3 the update is gated by M1's drift score and from Phase 4 it
replays M3 prototypes. No task labels, no task IDs (Section 7).

Guardrails (Section 8): brief single-pass updates (~1-3 SGD steps), adapter LR ~5e-4.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class Adapter(nn.Module):
    """Residual bottleneck adapter over frozen features (kept lightweight)."""

    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)  # start as identity (residual)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.relu(self.fc1(x)))


class OnlineLearner(nn.Module):
    """Trainable head (+ optional adapter) on top of frozen cached features."""

    def __init__(self, feat_dim: int, n_classes: int, use_adapter: bool = True, hidden: int = 256):
        super().__init__()
        self.adapter = Adapter(feat_dim, hidden) if use_adapter else nn.Identity()
        self.head = nn.Linear(feat_dim, n_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.adapter(x))


@dataclass
class UpdateResult:
    loss: float
    n_steps: int


def online_update(
    model: OnlineLearner,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    steps: int = 2,
    replay: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> UpdateResult:
    """Brief single-pass update on the recent batch (+ optional prototype replay).

    `replay` is (features, labels) drawn from M3 in later phases; here it is None,
    which is exactly what makes this the naive-fine-tuning forgetting floor.
    """
    model.train()
    last = 0.0
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        if replay is not None:
            rx, ry = replay
            loss = loss + F.cross_entropy(model(rx), ry)
        loss.backward()
        optimizer.step()
        last = float(loss.detach())
    return UpdateResult(loss=last, n_steps=steps)


@torch.no_grad()
def predict(model: OnlineLearner, x: torch.Tensor) -> torch.Tensor:
    model.eval()
    return model(x).argmax(dim=1)
