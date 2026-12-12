"""Arrival-driven model/prototype aggregation with actual model-version staleness.

FedAsync-style interpolation with polynomial staleness is an independent
adaptation to the new unsupervised model, not a native FedAsync reproduction.
All packet fields must be postprocessing of protected moments/public metadata.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import struct

import torch


@dataclass
class Packet:
    client: int
    group: int
    base_version: int
    dispatch_time: float
    arrival_time: float
    model: torch.Tensor
    prototypes: torch.Tensor
    drift: float

    def payload_bytes(self):
        # Actual tensor payload plus fixed scalar metadata, excluding transport overhead.
        return self.model.numel() * self.model.element_size() + self.prototypes.numel() * self.prototypes.element_size() + 48

    def to_bytes(self):
        if self.model.dtype != torch.float32 or self.prototypes.dtype != torch.float32:
            raise ValueError("wire schema requires float32 tensors")
        header = struct.pack("<iiqdddII", self.client, self.group, self.base_version,
                             self.dispatch_time, self.arrival_time, self.drift,
                             self.model.numel(), len(self.prototypes))
        return header + self.model.detach().cpu().contiguous().numpy().tobytes() + self.prototypes.detach().cpu().contiguous().numpy().tobytes()


@dataclass
class ProtectedAlert:
    client: int
    dispatch_time: float
    arrival_time: float
    drift: float
    normality_score: float
    is_anomaly: bool

    def payload_bytes(self):
        # Fixed binary schema: int32 client, int32 flag, four float64 values.
        return 40

    def to_bytes(self):
        return struct.pack("<iIdddd", self.client, int(self.is_anomaly), self.dispatch_time,
                           self.arrival_time, self.drift, self.normality_score)


class ArrivalQueue:
    def __init__(self):
        self._heap, self._order = [], 0

    def push(self, packet):
        if packet.arrival_time < packet.dispatch_time:
            raise ValueError("arrival precedes dispatch")
        heapq.heappush(self._heap, (packet.arrival_time, self._order, packet))
        self._order += 1

    def pop(self):
        return heapq.heappop(self._heap)[2]

    def peek_time(self):
        return self._heap[0][0] if self._heap else math.inf

    def __bool__(self):
        return bool(self._heap)


class AsyncNormalityServer:
    def __init__(self, initial: list[torch.Tensor], alpha=0.25, stale_power=0.5,
                 drift_weight=False, max_staleness=100000, prototype_budget=20):
        self.models = [p.detach().clone() for p in initial]
        self.versions = [0] * len(initial)
        self.banks = [None] * len(initial)
        self.alpha, self.stale_power, self.drift_weight = alpha, stale_power, drift_weight
        self.max_staleness, self.prototype_budget = max_staleness, prototype_budget
        self.trace = []
        self.alerts = []

    def snapshot(self, group):
        return self.models[group].clone(), self.versions[group]

    def receive(self, packet):
        if isinstance(packet, ProtectedAlert):
            if not 0 <= packet.drift <= 1 or not math.isfinite(packet.normality_score):
                raise ValueError("invalid protected alert")
            row = {"client": packet.client, "dispatch_time": packet.dispatch_time,
                   "arrival_time": packet.arrival_time, "protected_drift": packet.drift,
                   "protected_normality_score": packet.normality_score, "protected_alarm": packet.is_anomaly,
                   "payload_bytes": packet.payload_bytes()}
            self.alerts.append(row)
            return row
        group = packet.group
        if not 0 <= group < len(self.models) or packet.model.shape != self.models[group].shape:
            raise ValueError("invalid group or model shape")
        if packet.prototypes.ndim != 2 or not len(packet.prototypes) or packet.prototypes.shape[1] != packet.model.numel():
            raise ValueError("invalid prototype shape")
        before_version = self.versions[group]
        stale = before_version - packet.base_version
        if stale < 0:
            raise ValueError("packet references a future server model")
        if not 0 <= packet.drift <= 1 or not torch.isfinite(packet.model).all() or not torch.isfinite(packet.prototypes).all():
            raise ValueError("invalid protected payload")
        accepted = stale <= self.max_staleness
        alpha = self.alpha / (1 + stale) ** self.stale_power
        if self.drift_weight:
            alpha *= 0.5 + 0.5 * packet.drift
        before = self.models[group].clone()
        if accepted:
            self.models[group] = (1 - alpha) * before + alpha * packet.model
            bank = packet.prototypes.clone()
            if self.banks[group] is not None:
                bank = torch.cat((self.banks[group], bank))
            # Public deterministic coreset; every vector already protected.
            indices = torch.linspace(0, len(bank) - 1, min(len(bank), self.prototype_budget), device=bank.device).long()
            self.banks[group] = bank[indices]
            self.versions[group] += 1
        change = self.models[group] - before
        row = {"client": packet.client, "group": group, "dispatch_time": packet.dispatch_time,
               "arrival_time": packet.arrival_time, "base_version": packet.base_version,
               "server_version_before": before_version, "server_version_after": self.versions[group],
               "model_version_staleness": stale, "accepted": accepted,
               "mixing_alpha": alpha if accepted else 0.0, "protected_drift": packet.drift,
               "applied_update_norm": float(change.norm()), "tensor_and_metadata_payload_bytes": packet.payload_bytes(),
               # M5 attributes the update that was actually applied, not a separate rerun.
               "attribution_projection": float(torch.dot(packet.model - before, change) / change.norm().clamp_min(1e-12)) * (alpha if accepted else 0.0)}
        self.trace.append(row)
        return row

    def receive_barrier(self, packets):
        """Synchronous comparison: one sample-balanced cohort average per group.

        All selected clients in a cohort must have dispatched from the same version.
        Each packet represents one fixed public feature block, so weights are equal.
        """
        rows = []
        for group in range(len(self.models)):
            cohort = [p for p in packets if p.group == group]
            if not cohort:
                continue
            version = self.versions[group]
            if any(p.base_version != version for p in cohort):
                raise ValueError("synchronous cohort must share current base version")
            before = self.models[group].clone()
            self.models[group] = torch.stack([p.model for p in cohort]).mean(0)
            self.versions[group] += 1
            bank = torch.cat([p.prototypes for p in cohort])
            ids = torch.linspace(0, len(bank) - 1, min(len(bank), self.prototype_budget), device=bank.device).long()
            self.banks[group] = bank[ids]
            for p in cohort:
                row = {"client": p.client, "group": group, "dispatch_time": p.dispatch_time,
                       "arrival_time": max(q.arrival_time for q in cohort), "base_version": p.base_version,
                       "server_version_before": version, "server_version_after": self.versions[group],
                       "model_version_staleness": 0, "accepted": True, "mixing_alpha": 1 / len(cohort),
                       "protected_drift": p.drift, "applied_update_norm": float((self.models[group] - before).norm()),
                       "tensor_and_metadata_payload_bytes": p.payload_bytes(), "synchronous_barrier": True}
                rows.append(row)
        self.trace.extend(rows)
        return rows
