"""Supervised ROUND-BASED federation with concept clustering and event selection.

Setup that exposes SPATIAL forgetting: N cameras split into G concept groups (disjoint
CORe50 category subsets) over domain-shifted sessions. A single global model must
serve conflicting concepts (interference); grouping concept-similar clients into
per-cluster models resists this.

Controls are measured on personalized accuracy and transmission counts:
  A) single global FedAvg (all clients every round)                 -> spatial-forgetting baseline
  B) clustered FedAvg  (per-cluster model, all members every round) -> clustering benefit
  C) clustered + event-triggered participation + drift weights
  D) event-triggered participation without drift weights
  E) drift weights without event-triggered participation

KMeans on warmup head weights is an inspired clustering CONTROL, not a complete
Concept Matching reproduction. Every comparison starts from fresh clients,
detectors and RNGs and a shared server initialization. All transmitted updates use
the current round's server model. This experiment does NOT simulate asynchronous
network arrival or stale model versions. Legacy metric keys containing "async"
are retained for callers but explicitly scoped by the result's setting/notes.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict

import numpy as np
import torch
from omegaconf import DictConfig
from sklearn.cluster import KMeans

from sentinel.data.stream import FeatureCache
from sentinel.federation import FederatedClient, FedAvgServer, aggregate, get_parameters, set_parameters
from sentinel.modules.m2_online_learner import OnlineLearner
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger

TEST_SESSIONS = (3, 7, 10)


def _rows(cache, sessions, cats, device):
    sess_mask = torch.zeros(len(cache), dtype=torch.bool)
    for s in sessions:
        sess_mask |= cache.session == s
    cat_mask = torch.zeros(len(cache), dtype=torch.bool)
    for c in cats:
        cat_mask |= cache.category == c
    return torch.nonzero(sess_mask & cat_mask, as_tuple=True)[0].to(device)


def _rel_update_norm(params, ref) -> float:
    num = sum(float((p - g).pow(2).sum()) for p, g in zip(params, ref)) ** 0.5
    den = sum(float(g.pow(2).sum()) for g in ref) ** 0.5 + 1e-8
    return num / den


def _staleness_decay(gap: int, half_life: float) -> float:
    return float(0.5 ** (gap / half_life))


def _cluster_purity(pred, true) -> float:
    pred, true = np.array(pred), np.array(true)
    return sum(np.bincount(true[pred == k]).max() for k in set(pred.tolist()) if (pred == k).any()) / len(pred)


def _train(clients, cluster_of, feat_dim, n_classes, device, rounds, async_mode,
           trigger_eps, half_life, group_test, true_group, seed,
           weight_by_d=True, drift_trigger=True, initial_params=None):
    # P0-1 coupling: weight_by_d/drift_trigger = SHARED (M4 consumes M1 d for weight + async trigger);
    # both False = DECOUPLED M4 (plain FedAvg on a fixed every-round schedule, w = n).
    servers = {k: FedAvgServer(feat_dim, n_classes, device) for k in set(cluster_of)}
    if initial_params is not None:
        for server in servers.values():
            set_parameters(server.global_model, initial_params)
    comm = 0
    for r in range(rounds):
        per_cluster = defaultdict(list)
        for cl in clients:
            ck = cluster_of[cl.cid]
            g = servers[ck].parameters()
            params, n, info = cl.fit(g)
            d_client = float(info.get("d", 0.0))          # FIX4: the client's REAL peak M1 drift score
            drifted = info.get("drift_hits", 0) > 0
            fire = drifted if drift_trigger else True     # decoupled M4 = fixed every-round schedule
            triggered = (not async_mode) or (r == 0) or fire
            if triggered:
                dfac = (d_client + 1e-3) if weight_by_d else 1.0
                # The client has JUST downloaded this round's current model.
                # Time since last transmission is not model-version staleness.
                w = float(n) * dfac
                per_cluster[ck].append((params, w))
                comm += 1
        for ck, res in per_cluster.items():
            if res:
                set_parameters(servers[ck].global_model, aggregate(res))
    acc = float(np.mean([
        clients[k].evaluate(group_test[true_group[k]], params=servers[cluster_of[k]].parameters())
        for k in range(len(clients))
    ]))
    return servers, comm, acc


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m4a
    seed = cfg.get("seed", 0)
    set_seed(seed)

    cache = FeatureCache.load(f"{cfg.paths.cache}/{c.dataset}/{cfg.backbone.name}")
    emb = cache.embeddings.to(device).float()
    labels = cache.labels("category").to(device).long()
    n_classes = int(labels.max()) + 1

    G = c.get("groups", 2)
    cats = list(range(n_classes))
    group_cats = [cats[i * n_classes // G : (i + 1) * n_classes // G] for i in range(G)]
    train_sessions = [s for s in sorted(set(cache.session.tolist())) if s not in TEST_SESSIONS]
    n_clients = c.get("n_clients", 8)
    true_group = [k % G for k in range(n_clients)]
    client_session = [train_sessions[k % len(train_sessions)] for k in range(n_clients)]

    def make_client(cid):
        rows = _rows(cache, [client_session[cid]], group_cats[true_group[cid]], device)
        return FederatedClient(cid, cache.feat_dim, n_classes, rows, emb, labels, device,
                               lr=c.get("lr", 1e-2), batch_size=c.get("batch_size", 64),
                               local_epochs=c.get("local_epochs", 1), sgd_steps=c.get("sgd_steps", 1),
                               track_drift=True, seed=seed)

    group_test = [_rows(cache, TEST_SESSIONS, group_cats[g], device) for g in range(G)]

    # --- concept clustering on client MODEL signatures (Concept Matching [10]) ---
    shared_init = get_parameters(OnlineLearner(cache.feat_dim, n_classes).to(device))
    sigs = []
    for cl in [make_client(k) for k in range(n_clients)]:
        p, _, _ = cl.fit(shared_init)  # 1 warmup local-train round
        sigs.append(cl.model.head.weight.detach().flatten().cpu().numpy())
    km = KMeans(n_clusters=G, n_init=10, random_state=seed).fit(np.stack(sigs))
    cluster_of = km.labels_.tolist()
    purity = _cluster_purity(cluster_of, true_group)

    rounds = c.get("rounds", 20)
    eps = c.get("trigger_eps", 0.05)
    hl = c.get("staleness_half_life", 3.0)
    common = dict(feat_dim=cache.feat_dim, n_classes=n_classes, device=device, rounds=rounds,
                  trigger_eps=eps, half_life=hl, group_test=group_test, true_group=true_group, seed=seed)

    arm_resources = {}

    def arm(name, assignment, event_participation, weight_by_d):
        # Warmup signatures must not leave detector/RNG state in evaluation arms.
        fresh_clients = [make_client(k) for k in range(n_clients)]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        trained = _train(fresh_clients, assignment, async_mode=event_participation,
                         weight_by_d=weight_by_d, drift_trigger=event_participation,
                         initial_params=shared_init, **common)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        payload_bytes = sum(p.numel() * p.element_size() for p in shared_init)
        arm_resources[name] = {
            "elapsed_seconds_cached_training_and_evaluation": time.perf_counter() - start,
            "client_fit_calls": rounds * n_clients,
            "training_examples_including_repeated_epochs": rounds * c.get("local_epochs", 1)
                * sum(cl.n_examples() for cl in fresh_clients),
            "upload_tensor_payload_bytes": trained[1] * payload_bytes,
            "download_tensor_payload_bytes": rounds * n_clients * payload_bytes,
            "model_tensor_payload_bytes": payload_bytes,
            "excludes": "warmup, clustering, feature extraction, protocol/transport overhead",
        }
        log.info("Journal federation arm %s: accuracy=%.6f uploads=%d elapsed=%.1fs",
                 name, trained[2], trained[1], arm_resources[name]["elapsed_seconds_cached_training_and_evaluation"])
        return trained

    _, comm_A, acc_A = arm("global", [0] * n_clients, False, False)
    _, comm_B, acc_B = arm("clustered", cluster_of, False, False)
    _, comm_C, acc_C = arm("shared", cluster_of, True, True)
    _, comm_event, acc_event = arm("event_only", cluster_of, True, False)
    _, comm_weight, acc_weight = arm("weight_only", cluster_of, False, True)
    # The old decoupled/every-round condition now equals B: same model, n-only
    # weights, fresh updates. Reuse it explicitly rather than duplicate a run.
    comm_Cd, acc_Cd = comm_B, acc_B

    result = {
        "run_id": run_id, "module": "M4_aggregation", "phase": 6,
        "dataset": c.dataset, "n_clients": n_clients, "groups": G,
        "setting": "supervised static-client round-based federation; no delayed arrivals",
        "fresh_state_per_arm": True, "common_server_initialization": True,
        "network_model_staleness_simulated": False,
        "clustering_signature": "supervised warmup head weights; KMeans control, not full Concept Matching",
        "warmup_client_fits_not_in_transmission_count": n_clients,
        "cluster_of": cluster_of, "true_group": true_group, "cluster_purity": purity,
        "rounds": rounds,
        "arm_resources": arm_resources,
        "all_clients_train_and_download_each_round": True,
        "A_single_global_acc": acc_A, "A_comm": comm_A,
        "B_clustered_sync_acc": acc_B, "B_comm": comm_B,
        "C_clustered_async_acc": acc_C, "C_comm": comm_C,
        "Cdecoupled_acc": acc_Cd, "Cdecoupled_comm": comm_Cd,   # decoupled M4 (plain FedAvg)
        "event_only_acc": acc_event, "event_only_comm": comm_event,
        "weight_only_acc": acc_weight, "weight_only_comm": comm_weight,
        "weight_gain_at_matched_events": acc_C - acc_event,
        "event_gain_with_n_only_weights": acc_event - acc_B,
        "Cdecoupled_alias_of": "B_clustered_sync",
        "legacy_async_keys_mean_event_participation_only": True,
        "coupling_gain_acc": acc_C - acc_Cd,                    # shared-d M4 minus decoupled M4
        "clustering_gain_acc": acc_B - acc_A,
        "async_comm_reduction_vs_sync": 1.0 - comm_C / max(1, comm_B),
        "async_acc_retention_vs_sync": acc_C / max(1e-9, acc_B),
    }
    rp = RunPaths(module="M4_aggregation", run_id=run_id).make()
    rp.write_metrics(result)
    log.info("M4 async: A(global)=%.3f B(clustered)=%.3f C(shared-d)=%.3f Cdecoupled=%.3f | couplingΔ=%+.3f | purity=%.2f | comm C/Cd=%d/%d",
             acc_A, acc_B, acc_C, acc_Cd, result["coupling_gain_acc"], purity, comm_C, comm_Cd)
    if wandb_run is not None:
        wandb_run.log({k: result[k] for k in ("A_single_global_acc", "B_clustered_sync_acc", "C_clustered_async_acc")})
    print(json.dumps(result, indent=2))
    return result
