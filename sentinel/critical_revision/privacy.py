"""One-time Gaussian moment releases for disjoint, public feature blocks.

Adjacency replaces ONE cached frame-feature record, with public length/partition.
All learned state and outbound decisions must use these releases exclusively.
Gaussian/zCDP analysis is an ideal-real-arithmetic argument, not a certification of
Python floating point, hardware side channels, person-level privacy or local scores.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random

import torch


def rho_from_epsilon(epsilon: float, delta: float) -> float:
    if not math.isfinite(epsilon) or epsilon <= 0 or not 0 < delta < 1:
        raise ValueError("require finite positive epsilon and delta in (0,1)")
    log_delta = math.log(1.0 / delta)
    return (epsilon / (math.sqrt(log_delta + epsilon) + math.sqrt(log_delta))) ** 2


def epsilon_from_rho(rho: float, delta: float) -> float:
    if rho < 0 or not math.isfinite(rho) or not 0 < delta < 1:
        raise ValueError("invalid composition parameters")
    return rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))


@dataclass(frozen=True)
class ProtectedMoments:
    key: str
    mean: torch.Tensor
    second: torch.Tensor

    def clone(self):
        return ProtectedMoments(self.key, self.mean.clone(), self.second.clone())


def bounded_statistics(features: torch.Tensor) -> torch.Tensor:
    if features.ndim != 2 or not len(features) or not torch.isfinite(features).all():
        raise ValueError("require nonempty finite feature rows")
    x = features / features.norm(dim=1, keepdim=True).clamp_min(1.0)
    # ||[x,x^2]/sqrt(2)|| <= 1 whenever ||x|| <= 1.
    return torch.cat((x, x.square()), dim=1) / math.sqrt(2.0)


class DisjointMomentSanitizer:
    """Memoize each public block; reject overlap so a record is never re-noised.

    No caller-supplied/public random seed controls privacy noise. SystemRandom
    uses OS entropy; the sampler still uses ordinary finite-precision arithmetic.
    Caches contain only protected moments, never raw features or noise seeds.
    """

    def __init__(self, block_size=128, epsilon=8.0, delta=1e-6):
        if block_size < 2:
            raise ValueError("block_size must be at least two")
        self.block_size, self.epsilon, self.delta = block_size, epsilon, delta
        self.rho = None if epsilon is None else rho_from_epsilon(epsilon, delta)
        self.sensitivity = 2.0 / block_size
        self.sigma = 0.0 if self.rho is None else self.sensitivity / math.sqrt(2.0 * self.rho)
        self._rng = random.SystemRandom()
        self._records, self._blocks = set(), {}
        self._cache = {}

    @torch.no_grad()
    def release(self, key: str, record_ids: tuple, features: torch.Tensor) -> ProtectedMoments:
        if len(record_ids) != len(features) or len(record_ids) > self.block_size or len(set(record_ids)) != len(record_ids):
            raise ValueError("IDs must be unique, public, and match a single fixed-size block")
        if key in self._cache:
            if record_ids != self._blocks[key]:
                raise ValueError("public block key was reused for different IDs")
            return self._cache[key].clone()
        if self._records.intersection(record_ids):
            raise ValueError("overlapping blocks would spend additional record privacy")
        stats = bounded_statistics(features)
        # Public final-block zero padding: denominator never depends on values.
        value = stats.sum(0) / self.block_size
        if self.sigma:
            noise = torch.tensor([self._rng.gauss(0.0, self.sigma) for _ in range(value.numel())],
                                 dtype=value.dtype, device=value.device)
            value = value + noise
        dim = features.shape[1]
        # Undo zero padding using the PUBLIC final-block count. This is
        # postprocessing; the injected noise scales up by exactly the same factor.
        scale = math.sqrt(2.0) * self.block_size / len(record_ids)
        mean = (value[:dim] * scale).clamp(-1, 1)
        second = (value[dim:] * scale).clamp(0, 1)
        # Valid diagonal moments by postprocessing; no raw features used here.
        second = torch.maximum(second, mean.square() + 1e-4)
        released = ProtectedMoments(key, mean, second)
        self._records.update(record_ids)
        self._blocks[key] = record_ids
        self._cache[key] = released
        return released.clone()

    def ledger(self):
        return {"adjacency": "replace one cached frame-feature record; public fixed length and partition",
                "protected": self.rho is not None, "epsilon_per_record": self.epsilon,
                "delta": self.delta, "rho_per_record": self.rho,
                "replacement_l2_sensitivity": self.sensitivity, "gaussian_std": self.sigma,
                "public_block_size": self.block_size, "released_blocks": len(self._cache),
                "unique_record_ids": len(self._records), "max_releases_per_record": 1,
                "composition": "disjoint records: maximum block rho, not sum across blocks; memoized reuse is postprocessing",
                "sampler": "OS-entropy SystemRandom.gauss; no noise seed is published; finite precision is not certified",
                "scope_excludes": ["person/video/client-level adjacency", "raw local query scores and audit labels",
                                   "private lengths or participation", "hardware side channels",
                                   "joint publication with unprotected comparator outputs"]}
