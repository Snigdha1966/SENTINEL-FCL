"""Continual-learning metrics (Section 9).

Given an accuracy matrix R where R[i][j] = accuracy on experience j's test set
AFTER training through experience i (i, j in 0..T-1), compute:

- Average Accuracy (ACC): mean over j of R[T-1][j]  (final avg over all experiences)
- Backward Transfer (BWT): mean_{j<T-1} (R[T-1][j] - R[j][j])   (negative => forgetting)
- Forgetting: mean_{j<T-1} (max_{i<T-1} R[i][j] - R[T-1][j])   (>=0; higher => more forgetting)

Also a prequential (test-then-train) online accuracy helper.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CLMetrics:
    avg_accuracy: float      # ACC
    bwt: float               # backward transfer
    forgetting: float        # average forgetting
    final_per_experience: list[float]
    n_experiences: int


def compute_cl_metrics(acc_matrix: list[list[float]] | np.ndarray) -> CLMetrics:
    R = np.asarray(acc_matrix, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"acc_matrix must be square (T x T); got {R.shape}")
    T = R.shape[0]
    final = R[T - 1]
    acc = float(final.mean())
    if T > 1:
        bwt = float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)]))
        forgetting = float(
            np.mean([max(R[i, j] for i in range(j, T - 1)) - R[T - 1, j] for j in range(T - 1)])
        )
    else:
        bwt = 0.0
        forgetting = 0.0
    return CLMetrics(
        avg_accuracy=acc,
        bwt=bwt,
        forgetting=forgetting,
        final_per_experience=[float(x) for x in final],
        n_experiences=T,
    )


class PrequentialAccuracy:
    """Test-then-train running accuracy over a stream (online accuracy)."""

    def __init__(self) -> None:
        self.correct = 0
        self.total = 0

    def update(self, n_correct: int, n: int) -> None:
        self.correct += int(n_correct)
        self.total += int(n)

    @property
    def value(self) -> float:
        return self.correct / self.total if self.total else 0.0
