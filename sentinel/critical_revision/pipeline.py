"""One M1--M6 loop, label-free fitting, protected egress, real arrival semantics.

Raw queries are scored locally BEFORE observing their block; query values and
labels never enter client learning, scheduling, grouping or server objects.
The frozen encoder is upstream in the verified framewise feature cache.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
import torch

from sentinel.modules.m1_drift_sentinel import DriftSentinel
from .privacy import ProtectedMoments
from .normality import MomentMemory, NormalityLearner
from .async_server import Packet, ProtectedAlert, ArrivalQueue, AsyncNormalityServer


@dataclass(frozen=True)
class LoopConfig:
    method: str = "shared_async"
    dim: int = 16
    memory_budget: int = 20
    local_steps: int = 2
    learning_rate: float = 0.02
    quarantine_quantile: float = 0.99
    delay_profile: str = "heterogeneous"
    max_staleness: int = 100000

    @property
    def federated(self):
        return self.method in {"sync_gated", "async_every", "async_gated", "async_clustered", "shared_async"}

    @property
    def groups(self):
        return 2 if self.method in {"sync_gated", "async_clustered", "shared_async"} else 1

    @property
    def gated(self):
        return self.method not in {"frozen", "local_always", "async_every"}


class ProtectedClient:
    def __init__(self, cid, bootstrap, calibration, config, seed):
        if not bootstrap or not calibration:
            raise ValueError("each client needs disjoint normal initialization/calibration blocks")
        self.cid, self.config = cid, config
        self.model = NormalityLearner(config.dim).to(bootstrap[0].mean.device)
        self.model.initialize(bootstrap)
        self.memory = MomentMemory(config.memory_budget)
        self.remote_memory = None
        self.detector = DriftSentinel(warmup=6, min_threshold=0.6, min_gap=2, seed=seed)
        self.recent = deque(maxlen=4)
        self.calibration = calibration
        self.updates, self.events, self.steps = 0, 0, 0
        self.last = bootstrap[-1]
        # Leave bounded capacity for actual online M1-gated memory growth.
        initial = np.linspace(0, len(bootstrap) - 1, min(8, config.memory_budget, len(bootstrap)), dtype=int)
        for i in initial:
            self.memory.offer(bootstrap[i])
        # Offline normal initialization is not the online monitoring timeline.
        # Seed a reference, but do not import threshold history across shuffled/
        # multi-video initialization data. Online warmup starts at deployment.
        self.recent.extend(v.mean for v in bootstrap[-4:])
        self.detector.update(torch.stack(list(self.recent)))
        self.trace = []

    @torch.no_grad()
    def group(self, server):
        losses = []
        for vector in server.models:
            dim = self.config.dim
            mean, logvar = vector[:dim], vector[dim:]
            losses.append(float((0.5 * ((self.last.second - 2 * self.last.mean * mean + mean.square()).clamp_min(0)
                                        / logvar.exp() + logvar)).mean()))
        return int(np.argmin(losses))

    @torch.no_grad()
    def score_private_query(self, features):
        # Does not write to any model, memory, gate or outbound state.
        return self.model.score_local(features, self.active_memory())

    def active_memory(self):
        combined = MomentMemory(2 * self.config.memory_budget)
        combined.items = list(self.memory.items)
        if self.remote_memory is not None:
            combined.items += list(self.remote_memory.items)
        return combined

    def download_memory(self, payload):
        self.remote_memory = MomentMemory(self.config.memory_budget)
        if payload is not None:
            for i, row in enumerate(payload):
                self.remote_memory.offer(ProtectedMoments("server_" + str(i), row[:self.config.dim], row[self.config.dim:]))

    def observe(self, value: ProtectedMoments):
        self.recent.append(value.mean)
        reading = self.detector.update(torch.stack(list(self.recent)))
        self.events += int(reading.is_drift)
        with torch.no_grad():
            cm = torch.stack([v.mean for v in self.calibration])
            cq = torch.stack([v.second for v in self.calibration])
            threshold = float(self.model.expected_nll(cm, cq).quantile(self.config.quarantine_quantile))
            incoming = float(self.model.expected_nll(value.mean, value.second))
        admitted = incoming <= threshold
        fit = self.config.method != "frozen" and admitted and (reading.is_drift or not self.config.gated)
        memory_before = len(self.memory.items)
        result = {"optimizer_steps": 0, "parameter_delta_norm": 0.0, "loss": None}
        if fit:
            anchor = self.model.vector()
            result = self.model.fit_moments(value, self.active_memory(), self.config.local_steps,
                                             self.config.learning_rate, anchor=anchor)
            self.memory.offer(value, allow_grow=reading.is_drift or not self.config.gated)
            self.updates += 1
            self.steps += result["optimizer_steps"]
        self.last = value
        row = {"block": value.key, "client": self.cid, "d": reading.d,
               "threshold": reading.threshold, "drift_event": reading.is_drift,
               "normality_threshold": threshold, "protected_expected_nll": incoming,
               "admitted": admitted, "did_update": fit, **result}
        row.update(prototypes_before=memory_before, prototypes_after=len(self.memory.items))
        self.trace.append(row)
        return row


def _initial_server(clients, config):
    vectors = torch.stack([client.model.vector() for client in clients])
    groups = min(config.groups, len(clients))
    centers = vectors[torch.linspace(0, len(clients) - 1, groups, device=vectors.device).long()].clone()
    # Small deterministic GPU k-means using protected model vectors only.
    for _ in range(20):
        labels = torch.cdist(vectors, centers).argmin(1)
        updated = torch.stack([vectors[labels == g].mean(0) if bool((labels == g).any()) else centers[g]
                               for g in range(groups)])
        if torch.allclose(updated, centers):
            break
        centers = updated
    server = AsyncNormalityServer(list(centers), drift_weight=config.method == "shared_async",
                                  max_staleness=config.max_staleness, prototype_budget=config.memory_budget)
    for group in range(groups):
        members = [c for c in clients if c.group(server) == group]
        if members:
            bank = torch.cat([c.memory.payload() for c in members])
            idx = torch.linspace(0, len(bank) - 1, min(len(bank), config.memory_budget), device=bank.device).long()
            server.banks[group] = bank[idx]
    return server


def public_delay(profile, client, block, seed):
    # Independent of data, labels, drift or raw-device execution time.
    rng = np.random.default_rng(np.random.SeedSequence([seed, client, block, 713]))
    if profile == "light":
        return float(0.1 + 0.1 * rng.random())
    if profile == "heterogeneous":
        return float((0.2, 1.0, 3.0, 8.0)[client % 4] * rng.uniform(0.5, 1.5))
    if profile == "bursty":
        return float(rng.uniform(12, 24) if rng.random() < 0.15 else rng.uniform(0.1, 1.0))
    raise ValueError("unknown public delay profile")


def run_loop(bootstrap_clients, calibration_clients, streams, config, seed):
    """Streams contain (protected moment, PRIVATE local query, public row indices).

    Returns local query outputs separately from the protected outbound traces.
    Labels are intentionally absent from this API. All clients share the same
    fixed public feature projection. Each current query is scored before observe.
    """
    clients = [ProtectedClient(i, b, c, config, seed) for i, (b, c) in enumerate(zip(bootstrap_clients, calibration_clients))]
    server = _initial_server(clients, config) if config.federated else None
    queue = ArrivalQueue()
    outputs, initial_payload, download_bytes = [], 0, 0
    if server:
        # Initial model/prototype collection is real communication, not free warmup.
        initial_payload = sum(c.model.vector().numel() * 4 + c.memory.payload().numel() * 4 + 48 for c in clients)
        initial_payload += len(clients) * sum(v.numel() * 4 for v in server.models)

    def dispatch(cid, index, time):
        nonlocal download_bytes
        client = clients[cid]
        value, raw_query, rows = streams[cid][index]
        group, base_version = 0, 0
        if server:
            group = client.group(server)  # uses PREVIOUS protected summary, no current query.
            vector, base_version = server.snapshot(group)
            client.model.load_vector(vector)
            bank = server.banks[group]
            client.download_memory(bank)
            download_bytes += vector.numel() * vector.element_size()
            if bank is not None:
                download_bytes += bank.numel() * bank.element_size()
        scores = client.score_private_query(raw_query).detach().cpu()
        row = client.observe(value)
        outputs.append({"rows": rows, "scores": scores, "admitted": row["admitted"],
                        "did_update": row["did_update"], "client": cid,
                        "protected_expected_nll": row["protected_expected_nll"],
                        "protected_alarm": not row["admitted"]})
        if server:
            # A remote operator receives protected BLOCK-level anomaly alerts.
            # Raw per-frame scores remain on the trusted edge. Heartbeat timing is public.
            alert = ProtectedAlert(cid, time, time + public_delay(config.delay_profile, cid, index, seed),
                                   row["d"], row["protected_expected_nll"], not row["admitted"])
            queue.push(alert)
        should_send = server and (config.method in {"sync_gated", "async_every"} or row["did_update"])
        if should_send:
            return Packet(cid, group, base_version, time, time + public_delay(config.delay_profile, cid, index, seed),
                          client.model.vector(), client.memory.payload(), row["d"])
        return None

    if config.method == "sync_gated":
        time = 0.0
        for index in range(max(map(len, streams))):
            packets = [dispatch(cid, index, time) for cid in range(len(clients)) if index < len(streams[cid])]
            while queue:
                server.receive(queue.pop())
            server.receive_barrier(packets)
            time = max(p.arrival_time for p in packets) + 1.0
    else:
        # Public independent local clocks: no round barrier and multiple packets may
        # be in flight. Jobs capture the actual version available at dispatch.
        dispatches = sorted((index * (1 + 0.15 * cid) + 0.1 * cid, cid, index)
                            for cid, stream in enumerate(streams) for index in range(len(stream)))
        for time, cid, index in dispatches:
            while queue and queue.peek_time() <= time:
                server.receive(queue.pop())
            packet = dispatch(cid, index, time)
            if packet:
                queue.push(packet)
        while queue:
            server.receive(queue.pop())
    applied = server.trace if server else []
    return {"local_query_outputs": outputs,
            "protected_client_trace": [r for c in clients for r in c.trace],
            "protected_server_trace": applied,
            "protected_alert_trace": list(server.alerts) if server else [],
            "models": [c.model.vector() for c in clients],
            "protected_server_models": [p.clone() for p in server.models] if server else [],
            "protected_server_banks": [p.clone() if p is not None else None for p in server.banks] if server else [],
            "summary": {"windows": sum(map(len, streams)), "updates": sum(c.updates for c in clients),
                        "optimizer_steps": sum(c.steps for c in clients), "drift_events": sum(c.events for c in clients),
                        "stream_upload_packets": len(applied),
                        "initialization_payload_bytes": initial_payload,
                        "stream_upload_payload_bytes": sum(r["tensor_and_metadata_payload_bytes"] for r in applied),
                        "stream_download_model_bytes": download_bytes,
                        "protected_alert_payload_bytes": sum(a["payload_bytes"] for a in server.alerts) if server else 0,
                        "protected_alert_messages": len(server.alerts) if server else 0,
                        "stale_arrivals": sum(r["model_version_staleness"] > 0 for r in applied),
                        "max_model_version_staleness": max((r["model_version_staleness"] for r in applied), default=0),
                        "rejected_packets": sum(not r["accepted"] for r in applied),
                        "prototype_vectors": sum(len(c.memory.items) for c in clients),
                        "downloaded_prototype_vectors": sum(len(c.remote_memory.items) if c.remote_memory else 0 for c in clients),
                        "server_prototype_vectors": sum(len(b) if b is not None else 0 for b in server.banks) if server else 0,
                        "online_prototype_growth_events": sum(r["prototypes_after"] > r["prototypes_before"] for c in clients for r in c.trace),
                        "logical_finish_time": max([r["arrival_time"] for r in applied] + [r["arrival_time"] for r in server.alerts] + [0]) if server else 0,
                        "state_parameter_bytes": sum(c.model.vector().numel() * 4 for c in clients)}}
