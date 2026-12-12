"""Phase 9 requirement #2: validate the custom federated simulator against REAL Flower.

Runs ONE plain synchronous FedAvg configuration (CORe50, 8 session-clients, weighted
aggregation, centralized eval on held-out test sessions) through:
  (a) our custom FedAvgServer (sentinel/federation), and
  (b) real Flower (flwr) start_simulation with the stock FedAvg strategy,
using the SAME GPU local-training (FederatedClient.fit) in both so only the
aggregation/orchestration stack differs. Reports both global accuracies side by side;
they should match within RNG noise.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from omegaconf import DictConfig

from sentinel.data.stream import FeatureCache
from sentinel.experiments.m4_sync import TEST_SESSIONS, _rows_for_sessions
from sentinel.federation import FederatedClient, FedAvgServer, get_parameters, set_parameters
from sentinel.modules.m2_online_learner import OnlineLearner
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger


def _build(cfg, cache, emb, labels, device, seed):
    n_classes = int(labels.max()) + 1
    all_sessions = sorted(set(cache.session.tolist()))
    train_sessions = [s for s in all_sessions if s not in TEST_SESSIONS]
    test_rows = _rows_for_sessions(cache, TEST_SESSIONS, device)
    n_clients = cfg.get("n_clients", 8)
    client_sessions = {k: [] for k in range(n_clients)}
    for i, s in enumerate(train_sessions):
        client_sessions[i % n_clients].append(s)

    def make_client(cid):
        rows = _rows_for_sessions(cache, client_sessions[cid], device)
        return FederatedClient(cid, cache.feat_dim, n_classes, rows, emb, labels, device,
                               lr=cfg.get("lr", 1e-2), momentum=cfg.get("momentum", 0.9),
                               batch_size=cfg.get("batch_size", 64),
                               local_epochs=cfg.get("local_epochs", 1),
                               sgd_steps=cfg.get("sgd_steps", 1), seed=seed)
    return make_client, n_clients, n_classes, test_rows


def _eval_params(feat_dim, n_classes, params, emb, labels, rows, device):
    m = OnlineLearner(feat_dim, n_classes).to(device)
    set_parameters(m, params)
    m.eval()
    with torch.no_grad():
        return float((m(emb[rows]).argmax(1) == labels[rows]).float().mean())


def _run_custom(make_client, n_clients, feat_dim, n_classes, test_rows, emb, labels, device, rounds, init):
    clients = [make_client(k) for k in range(n_clients)]
    server = FedAvgServer(feat_dim, n_classes, device)
    set_parameters(server.global_model, init)
    for _ in range(rounds):
        server.fit_round(clients, sample_weight=True)
    return _eval_params(feat_dim, n_classes, server.parameters(), emb, labels, test_rows, device)


def _run_flower(make_client, n_clients, feat_dim, n_classes, test_rows, emb, labels, device, rounds, init, seed):
    import flwr as fl
    from flwr.common import ndarrays_to_parameters

    def to_np(params):
        return [p.detach().cpu().numpy() for p in params]

    def to_t(nds):
        return [torch.tensor(a, device=device) for a in nds]

    class FClient(fl.client.NumPyClient):
        def __init__(self, cid):
            self.fc = make_client(int(cid))

        def get_parameters(self, config):
            return to_np(get_parameters(self.fc.model))

        def fit(self, parameters, config):
            newp, n, _ = self.fc.fit(to_t(parameters))
            return to_np(newp), n, {}

        def evaluate(self, parameters, config):
            acc = self.fc.evaluate(test_rows, params=to_t(parameters))
            return float(1.0 - acc), int(len(test_rows)), {"accuracy": acc}

    def client_fn(cid):
        return FClient(cid).to_client()

    def evaluate_fn(server_round, parameters, config):
        acc = _eval_params(feat_dim, n_classes, to_t(parameters), emb, labels, test_rows, device)
        return float(1.0 - acc), {"accuracy": acc}

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0, fraction_evaluate=0.0,
        min_fit_clients=n_clients, min_available_clients=n_clients,
        initial_parameters=ndarrays_to_parameters(to_np(init)),
        evaluate_fn=evaluate_fn,
    )
    hist = fl.simulation.start_simulation(
        client_fn=client_fn, num_clients=n_clients,
        config=fl.server.ServerConfig(num_rounds=rounds), strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.12},
        ray_init_args={"include_dashboard": False, "ignore_reinit_error": True,
                       "num_cpus": min(8, n_clients), "log_to_driver": False},
    )
    # last centralized-eval accuracy
    accs = hist.metrics_centralized.get("accuracy", [])
    return float(accs[-1][1]) if accs else float("nan")


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m9v
    cache = FeatureCache.load(f"{cfg.paths.cache}/{c.dataset}/{cfg.backbone.name}")
    emb = cache.embeddings.to(device).float()
    labels = cache.labels(c.get("label_key", "category")).to(device).long()
    rounds = c.get("rounds", 15)

    per_seed = []
    for seed in list(c.get("seeds", [0, 1, 2])):
        set_seed(seed)
        make_client, n_clients, n_classes, test_rows = _build(c, cache, emb, labels, device, seed)
        init = get_parameters(OnlineLearner(cache.feat_dim, n_classes).to(device))
        custom = _run_custom(make_client, n_clients, cache.feat_dim, n_classes, test_rows,
                             emb, labels, device, rounds, init)
        flower = _run_flower(make_client, n_clients, cache.feat_dim, n_classes, test_rows,
                             emb, labels, device, rounds, init, seed)
        per_seed.append({"seed": seed, "custom_acc": custom, "flower_acc": flower,
                         "abs_diff": abs(custom - flower)})
        log.info("  seed %d: custom=%.4f flower=%.4f |diff|=%.4f", seed, custom, flower, abs(custom - flower))

    max_diff = max(r["abs_diff"] for r in per_seed)
    result = {
        "run_id": run_id, "module": "M4_aggregation", "phase": 9,
        "validation": "custom_simulator_vs_flower",
        "flwr_version": __import__("flwr").__version__,
        "rounds": rounds, "n_clients": c.get("n_clients", 8),
        "per_seed": per_seed,
        "custom_mean": float(np.mean([r["custom_acc"] for r in per_seed])),
        "flower_mean": float(np.mean([r["flower_acc"] for r in per_seed])),
        "max_abs_diff": max_diff,
        "match_within_noise": bool(max_diff < c.get("tolerance", 0.03)),
    }
    rp = RunPaths(module="M4_aggregation", run_id=run_id).make()
    rp.write_metrics(result)
    log.info("Flower validation: custom_mean=%.4f flower_mean=%.4f max|diff|=%.4f match=%s",
             result["custom_mean"], result["flower_mean"], max_diff, result["match_within_noise"])
    print(json.dumps(result, indent=2))
    return result
