"""Phase 5 runner: synchronous FedAvg plumbing (M4).

Partition CORe50 by acquisition session into N simulated cameras (domain-shifted,
all 10 categories present). Run plain FedAvg of adapter+head updates for R rounds
on the GPU. Done-criterion: the aggregated GLOBAL model beats any SINGLE client on a
held-out test set (test sessions), confirming the federation plumbing helps.
"""
from __future__ import annotations

import json

import torch
from omegaconf import DictConfig

from sentinel.data.stream import FeatureCache
from sentinel.federation import FederatedClient, FedAvgServer
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger

TEST_SESSIONS = (3, 7, 10)  # CORe50 standard held-out sessions


def _rows_for_sessions(cache: FeatureCache, sessions, device) -> torch.Tensor:
    mask = torch.zeros(len(cache), dtype=torch.bool)
    for s in sessions:
        mask |= cache.session == s
    return torch.nonzero(mask, as_tuple=True)[0].to(device)


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m4
    seed = cfg.get("seed", 0)
    set_seed(seed)

    cache = FeatureCache.load(f"{cfg.paths.cache}/{c.dataset}/{cfg.backbone.name}")
    emb = cache.embeddings.to(device).float()
    labels = cache.labels(c.get("label_key", "category")).to(device).long()
    n_classes = int(labels.max()) + 1

    all_sessions = sorted(set(cache.session.tolist()))
    train_sessions = [s for s in all_sessions if s not in TEST_SESSIONS]
    test_rows = _rows_for_sessions(cache, TEST_SESSIONS, device)

    # N clients dealt round-robin over the train sessions (each client = 1+ sessions)
    n_clients = c.get("n_clients", len(train_sessions))
    client_sessions = {k: [] for k in range(n_clients)}
    for i, s in enumerate(train_sessions):
        client_sessions[i % n_clients].append(s)

    def make_client(cid):
        rows = _rows_for_sessions(cache, client_sessions[cid], device)
        return FederatedClient(
            cid, cache.feat_dim, n_classes, rows, emb, labels, device,
            lr=c.get("lr", 1e-2), momentum=c.get("momentum", 0.9),
            batch_size=c.get("batch_size", 64), local_epochs=c.get("local_epochs", 1),
            sgd_steps=c.get("sgd_steps", 1), seed=seed,
        )

    clients = [make_client(k) for k in range(n_clients)]
    server = FedAvgServer(cache.feat_dim, n_classes, device)

    rounds = c.get("rounds", 20)
    round_acc = []
    for r in range(rounds):
        server.fit_round(clients, sample_weight=True)
        acc = server.evaluate(clients[0], test_rows)
        round_acc.append(acc)
        if (r + 1) % max(1, rounds // 5) == 0:
            log.info("round %d/%d: global test acc=%.3f", r + 1, rounds, acc)
    global_acc = round_acc[-1]

    # single-client baseline: one client trains alone for the SAME number of local epochs
    solo = make_client(0)
    solo.local_epochs = rounds * c.get("local_epochs", 1)
    solo_params, _, _ = solo.fit(_fresh_params(solo))
    solo_acc = solo.evaluate(test_rows, params=solo_params)

    result = {
        "run_id": run_id, "module": "M4_aggregation", "phase": 5,
        "dataset": c.dataset, "n_classes": n_classes, "n_clients": n_clients,
        "train_sessions": train_sessions, "test_sessions": list(TEST_SESSIONS),
        "client_sessions": {str(k): v for k, v in client_sessions.items()},
        "rounds": rounds, "round_acc": round_acc,
        "global_acc": global_acc, "single_client_acc": solo_acc,
        "global_beats_single": bool(global_acc > solo_acc),
    }
    rp = RunPaths(module="M4_aggregation", run_id=run_id).make()
    rp.write_metrics(result)
    torch.save({"global_model": server.global_model.state_dict()}, rp.checkpoints / "model.pt")
    log.info("M4 sync FedAvg: global=%.3f vs single-client=%.3f (beats=%s), %d clients x %d rounds",
             global_acc, solo_acc, result["global_beats_single"], n_clients, rounds)
    if wandb_run is not None:
        wandb_run.log({"global_acc": global_acc, "single_client_acc": solo_acc})
    print(json.dumps({k: v for k, v in result.items() if k != "round_acc"}, indent=2))
    return result


def _fresh_params(client: FederatedClient):
    from sentinel.federation import get_parameters
    from sentinel.modules.m2_online_learner import OnlineLearner
    m = OnlineLearner(client.model.head.in_features, client.model.head.out_features).to(client.device)
    return get_parameters(m)
