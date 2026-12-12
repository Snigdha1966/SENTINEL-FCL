"""Feature-cache reader + single-pass temporal streaming + per-client partition.

Because the backbone is frozen, training never touches pixels — it replays cached
embeddings in temporal order. `make_client_streams` splits one dataset into N
per-client temporal streams to simulate asynchronous cameras (Section 6.3).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch


@dataclass
class FeatureCache:
    """In-memory view of a cached dataset (embeddings + temporal metadata)."""

    embeddings: torch.Tensor      # (N, D) float
    session: torch.Tensor         # (N,) int
    obj: torch.Tensor             # (N,) int  (1..50)
    category: torch.Tensor        # (N,) int  (0..9)
    frame: torch.Tensor           # (N,) int
    relpaths: list[str]
    backbone: str
    feat_dim: int

    def __len__(self) -> int:
        return self.embeddings.shape[0]

    def labels(self, key: str = "category") -> torch.Tensor:
        if key == "category":
            return self.category
        if key in ("obj", "object"):
            return self.obj - 1  # 0-based
        raise ValueError(f"label key must be 'category' or 'obj', got {key}")

    @classmethod
    def load(cls, cache_dir: str | Path) -> "FeatureCache":
        cache_dir = Path(cache_dir)
        emb = torch.load(cache_dir / "embeddings.pt", map_location="cpu")
        idx = torch.load(cache_dir / "index.pt", map_location="cpu")
        man = json.loads((cache_dir / "manifest.json").read_text())
        return cls(
            embeddings=emb,
            session=idx["session"],
            obj=idx["obj"],
            category=idx["category"],
            frame=idx["frame"],
            relpaths=idx["relpaths"],
            backbone=man["backbone"],
            feat_dim=man["feat_dim"],
        )


class TemporalStream:
    """Single-pass iterator over a (subset of a) FeatureCache, in stored temporal order."""

    def __init__(
        self,
        cache: FeatureCache,
        row_indices: torch.Tensor | None = None,
        label_key: str = "category",
        batch_size: int = 32,
        device: torch.device | None = None,
    ):
        self.cache = cache
        self.rows = (
            torch.arange(len(cache)) if row_indices is None else row_indices
        )
        self.label_key = label_key
        self.batch_size = batch_size
        self.device = device
        self._all_labels = cache.labels(label_key)

    def __len__(self) -> int:
        return (len(self.rows) + self.batch_size - 1) // self.batch_size

    @property
    def n_samples(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, dict]]:
        for start in range(0, len(self.rows), self.batch_size):
            sel = self.rows[start : start + self.batch_size]
            x = self.cache.embeddings[sel]
            y = self._all_labels[sel]
            meta = {
                "session": self.cache.session[sel],
                "obj": self.cache.obj[sel],
                "frame": self.cache.frame[sel],
                "rows": sel,
            }
            if self.device is not None:
                x, y = x.to(self.device), y.to(self.device)
            yield x, y, meta


def class_incremental_split(
    cache: FeatureCache,
    label_key: str = "category",
    test_frac: float = 0.2,
    class_order: list[int] | None = None,
) -> tuple[list[int], list[torch.Tensor], list[torch.Tensor]]:
    """Split into per-class temporal blocks for a class-incremental stream.

    For each class, rows stay in temporal order; the last `test_frac` fraction is
    held out as that class's test set (a later/domain-shifted tail). Returns
    (classes, train_blocks, test_blocks) with row-index tensors. Concatenating
    train_blocks in class order gives the single-pass class-incremental stream,
    where each class is a new concept appearing over time.
    """
    labels = cache.labels(label_key)
    classes = class_order if class_order is not None else sorted(labels.unique().tolist())
    train_blocks, test_blocks = [], []
    for c in classes:
        rows = torch.nonzero(labels == c, as_tuple=True)[0]  # ascending == temporal
        n_test = int(len(rows) * test_frac)
        test_blocks.append(rows[len(rows) - n_test :] if n_test > 0 else rows[:0])
        train_blocks.append(rows[: len(rows) - n_test])
    return classes, train_blocks, test_blocks


def make_client_streams(
    cache: FeatureCache,
    n_clients: int,
    scheme: str = "by_session",
    **stream_kwargs,
) -> list[TemporalStream]:
    """Partition the cache into N per-client temporal streams (simulated cameras).

    - "by_session": sessions are dealt round-robin to clients; within a client,
      rows keep their global temporal order. Different clients thus meet the same
      concepts at different stream positions -> asynchronous concept emergence.
    - "contiguous": split the global temporal stream into N contiguous chunks.
    """
    n = len(cache)
    if scheme == "by_session":
        sessions = cache.session
        uniq = sorted(set(sessions.tolist()))
        client_of_session = {s: i % n_clients for i, s in enumerate(uniq)}
        assign = torch.tensor([client_of_session[int(s)] for s in sessions])
        return [
            TemporalStream(cache, torch.nonzero(assign == c, as_tuple=True)[0], **stream_kwargs)
            for c in range(n_clients)
        ]
    if scheme == "contiguous":
        bounds = torch.linspace(0, n, n_clients + 1).long()
        return [
            TemporalStream(cache, torch.arange(bounds[c], bounds[c + 1]), **stream_kwargs)
            for c in range(n_clients)
        ]
    raise ValueError(f"Unknown partition scheme '{scheme}'")
