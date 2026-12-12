"""P0-4: federated surveillance with GENUINE PER-CAMERA TEMPORAL DRIFT — the full loop end-to-end.

The keystone (m9_fedanomaly) treats each ShanghaiTech scene as a STATIC client. Reviewers noted the
loop's trigger/aggregation never actually activate on real drifting video (only M6 touches it). Here
each client's stream is a SEQUENCE of scenes concatenated along its OWN timeline, so its feature
distribution genuinely drifts at each scene change. We run the ENTIRE loop per client:

  M1 drift over the client's chunked stream -> (event-triggered) M3 prototype growth + transmission
  -> M4 async per-cluster aggregation -> M6 kNN anomaly scoring of that client's test frames.

Reports, per camera and aggregate: drift events fired, update_fraction (event-triggered vs every-chunk),
communication (transmissions), and anomaly AUC. This is the evidence that the trigger + aggregation
ACTIVATE on real drifting surveillance, not just the anomaly head.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from sklearn.cluster import KMeans

from sentinel.experiments.m9_fedanomaly import _auc_ap, _kmeans_protos, _knn_scores, _norm, _scene_map
from sentinel.modules.m1_drift_sentinel import DriftSentinel
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m9d
    seed = c.get("seed", 0)
    set_seed(seed)
    cache = Path(cfg.paths.cache) / "shanghaitech" / cfg.backbone.name
    tr = _norm(torch.load(cache / "train_emb.pt", map_location="cpu").to(device).float())
    te = _norm(torch.load(cache / "test_emb.pt", map_location="cpu").to(device).float())
    tel = torch.load(cache / "test_labels.pt", map_location="cpu").numpy()
    tr_clip = torch.load(cache / "train_meta.pt", map_location="cpu")["clip"].numpy()
    te_clip = torch.load(cache / "test_meta.pt", map_location="cpu")["clip"].numpy()
    root = Path(cfg.paths.datasets) / "shanghaitech"
    trf = [p for p in root.rglob("frames") if "TRAIN" in str(p).upper()][0]
    tef = [p for p in root.rglob("frames") if "TEST" in str(p).upper()][0]
    tr_scene = np.array([_scene_map(trf)[i] for i in tr_clip])
    te_scene = np.array([_scene_map(tef)[i] for i in te_clip])
    scenes = sorted(set(tr_scene) & set(te_scene))                       # scenes with train+test

    # --- build K clients, each a TIMELINE of several scenes (genuine temporal drift) ---
    K = c.get("n_clients", 6)
    P, k = c.get("protos_per_event", 24), c.get("k", 5)
    rounds, G = c.get("rounds", 12), c.get("groups", 3)
    g = torch.Generator().manual_seed(seed)
    perm = [scenes[i] for i in torch.randperm(len(scenes), generator=g).tolist()]
    # contiguous split of the scene permutation into K clients (each gets >=2 scenes where possible)
    client_scenes = [perm[i::K] for i in range(K)]                       # round-robin -> mixed timelines
    client_scenes = [cs for cs in client_scenes if len(cs) >= 2] or [perm]

    drift_events, upd_frac, cl_bank, cl_sig, cl_test, cl_lab = {}, {}, {}, {}, {}, {}
    for ci, cs in enumerate(client_scenes):
        # temporal stream = this client's scenes concatenated in timeline order (drift at boundaries)
        stream = torch.cat([tr[torch.tensor(tr_scene == s)] for s in cs], 0)
        s1 = DriftSentinel(ref_mode="previous", warmup=2, min_threshold=0.6, min_gap=1, seed=seed + ci)
        chunks = [ch for ch in torch.chunk(stream, rounds) if len(ch) > 1]
        protos, de, transmit = [], 0, 0
        for j, ch in enumerate(chunks):
            r = s1.update(ch)
            fire = r.is_drift or (j == 0)                                # bootstrap first chunk
            if fire:                                                     # M3 grow + event-triggered transmit
                de += int(r.is_drift)
                protos.append(_kmeans_protos(ch, P, seed))
                transmit += 1
        drift_events[ci] = de
        upd_frac[ci] = transmit / max(1, len(chunks))
        cl_bank[ci] = torch.cat(protos, 0) if protos else _kmeans_protos(stream, P, seed)
        cl_sig[ci] = stream.mean(0).cpu().numpy()
        m = np.isin(te_scene, cs)
        cl_test[ci] = te[torch.tensor(m)]; cl_lab[ci] = tel[m]

    clients = list(range(len(client_scenes)))
    # --- M4: concept-cluster clients by signature, aggregate per-cluster prototype banks ---
    G = min(G, len(clients))
    km = KMeans(n_clusters=G, n_init=5, random_state=seed).fit(np.stack([cl_sig[i] for i in clients]))
    cluster_of = {i: int(km.labels_[j]) for j, i in enumerate(clients)}
    group_bank = {gg: torch.cat([cl_bank[i] for i in clients if cluster_of[i] == gg], 0)
                  for gg in set(cluster_of.values())}
    global_bank = torch.cat([cl_bank[i] for i in clients], 0)

    def score(bank_fn):
        sc, lb = [], []
        for i in clients:
            s = _knn_scores(cl_test[i], bank_fn(i), k)
            sc.append(s); lb.append(cl_lab[i])
        return _auc_ap(np.concatenate(sc), np.concatenate(lb))[0]

    auc_fed = score(lambda i: group_bank[cluster_of[i]])       # full loop: M1->M3->M4(cluster)->M6
    auc_local = score(lambda i: cl_bank[i])                    # local-only (no aggregation)
    auc_fedavg = score(lambda i: global_bank)                  # plain global union (no clustering)

    total_chunks = sum(len([ch for ch in torch.chunk(
        torch.cat([tr[torch.tensor(tr_scene == s)] for s in cs], 0), rounds) if len(ch) > 1])
        for cs in client_scenes)
    comm_event = sum(1 + drift_events[i] for i in clients)     # bootstrap + drift-triggered
    comm_every = total_chunks
    result = {
        "run_id": run_id, "module": "M4_aggregation", "phase": 8, "dataset": "shanghaitech",
        "setting": "federated surveillance with PER-CAMERA TEMPORAL DRIFT (full loop end-to-end)",
        "n_clients": len(clients), "client_scenes": {i: client_scenes[i] for i in clients},
        "cluster_of": cluster_of, "rounds": rounds,
        "drift_events_per_client": drift_events,
        "mean_drift_events": float(np.mean(list(drift_events.values()))),
        "update_fraction_per_client": {i: round(upd_frac[i], 3) for i in clients},
        "mean_update_fraction": float(np.mean(list(upd_frac.values()))),
        "comm_event_triggered": comm_event, "comm_every_chunk": comm_every,
        "comm_reduction": 1.0 - comm_event / max(1, comm_every),
        "auc_fed_sentinel": auc_fed, "auc_local": auc_local, "auc_fedavg": auc_fedavg,
        "notes": "each client streams a SEQUENCE of ShanghaiTech scenes (temporal drift at scene "
                 "changes); M1 fires per client, M3 grows + transmits only on drift, M4 clusters + "
                 "aggregates, M6 kNN-scores. Evidence the trigger/aggregation activate on real drift.",
    }
    rp = RunPaths(module="M4_aggregation", run_id=run_id).make()
    rp.write_metrics(result)
    log.info("M9D drift-fed: clients=%d mean_drift_events=%.1f mean_upd_frac=%.2f | comm %d->%d (-%.0f%%) | "
             "AUC fed=%.3f local=%.3f fedavg=%.3f",
             len(clients), result["mean_drift_events"], result["mean_update_fraction"],
             comm_every, comm_event, 100 * result["comm_reduction"], auc_fed, auc_local, auc_fedavg)
    print(json.dumps(result, indent=2))
    return result
