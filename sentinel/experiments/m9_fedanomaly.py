"""Legacy federated surveillance anomaly diagnostic on ShanghaiTech.

This historical arm is not the paper's clean integrated comparison and does
not establish an end-to-end privacy guarantee or a native FedAvg baseline.

13 ShanghaiTech scenes = federated cameras/clients (natural multi-camera split). Each
client streams its scene's NORMAL frames online and builds a bounded prototype memory
(M3); M1 drift gates transmission (event-triggered, M2/M4); M4 aggregates client
prototype memories (drift-aware clustering); M6 scores test frames (kNN normality).
Unsupervised, frame-level AUC. ALL configs use the IDENTICAL ShanghaiTech ResNet-18
features (fairness). SEPARATE table, labeled "federated, surveillance".

Configs (memory unit = compressed prototypes unless noted):
  centralized_knn  - one global RAW-normal kNN bank (DATA-SHARING upper bound; not private)
  local_proto      - each client scores vs its OWN prototypes (no aggregation)
  fedavg_proto     - global bank = union of ALL clients' prototypes; every-round transmit
  fed_sentinel     - drift-aware: per-CLUSTER bank + EVENT-TRIGGERED transmit (M1/M4)
  er_local         - ER reference: raw reservoir of normals per client (SS: compare vs ER)

Reports per-camera + aggregate AUC/AP, communication saved, memory footprint, privacy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score, roc_auc_score

from sentinel.modules.m1_drift_sentinel import DriftSentinel
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger


def _scene_map(frames_dir: Path):
    names = sorted([d.name for d in frames_dir.iterdir() if d.is_dir()])
    return [n.split("_")[0] for n in names]  # scene = clip-name prefix (e.g. 01_001 -> 01)


def _norm(x):
    return x / (x.norm(dim=1, keepdim=True) + 1e-8)


def _kmeans_protos(feats: torch.Tensor, P: int, seed: int) -> torch.Tensor:
    x = feats.cpu().numpy()
    if len(x) <= P:
        return feats.clone()
    km = KMeans(n_clusters=P, n_init=3, random_state=seed).fit(x)
    return torch.tensor(km.cluster_centers_, dtype=torch.float32, device=feats.device)


@torch.no_grad()
def _knn_scores(test: torch.Tensor, bank: torch.Tensor, k: int, chunk=4096) -> np.ndarray:
    k = min(k, bank.shape[0])
    out = []
    for s in range(0, test.shape[0], chunk):
        d = torch.cdist(test[s:s + chunk], bank)
        out.append(d.topk(k, largest=False).values.mean(1))
    return torch.cat(out).cpu().numpy()


def _auc_ap(scores, labels):
    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(labels, scores)), float(average_precision_score(labels, scores))


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m9f
    set_seed(c.get("seed", 0))
    cache = Path(cfg.paths.cache) / "shanghaitech" / cfg.backbone.name
    tr = _norm(torch.load(cache / "train_emb.pt", map_location="cpu").to(device).float())
    te = _norm(torch.load(cache / "test_emb.pt", map_location="cpu").to(device).float())
    tel = torch.load(cache / "test_labels.pt", map_location="cpu").numpy()
    tr_clip = torch.load(cache / "train_meta.pt", map_location="cpu")["clip"].numpy()
    te_clip = torch.load(cache / "test_meta.pt", map_location="cpu")["clip"].numpy()

    # reconstruct scene (client) per frame from the sorted clip-dir order used at caching time
    root = Path(cfg.paths.datasets) / "shanghaitech"
    trf = [p for p in root.rglob("frames") if "TRAIN" in str(p).upper()][0]
    tef = [p for p in root.rglob("frames") if "TEST" in str(p).upper()][0]
    tr_scene_of_clip = _scene_map(trf)
    te_scene_of_clip = _scene_map(tef)
    tr_scene = np.array([tr_scene_of_clip[i] for i in tr_clip])
    te_scene = np.array([te_scene_of_clip[i] for i in te_clip])
    clients = sorted(set(tr_scene) & set(te_scene))
    log.info("federated ShanghaiTech: %d client-scenes %s", len(clients), clients)

    P, k = c.get("protos_per_client", 64), c.get("k", 5)
    G, rounds = c.get("groups", 4), c.get("rounds", 10)
    seed = c.get("seed", 0)

    # per-client data + compressed prototypes (M3) + drift events (M1) for event-triggering
    cl_train, cl_test, cl_lab, cl_proto, cl_sig, drift_events = {}, {}, {}, {}, {}, {}
    for ci in clients:
        cl_train[ci] = tr[torch.tensor(tr_scene == ci)]
        m = te_scene == ci
        cl_test[ci] = te[torch.tensor(m)]
        cl_lab[ci] = tel[m]
        cl_proto[ci] = _kmeans_protos(cl_train[ci], P, seed)
        cl_sig[ci] = cl_train[ci].mean(0).cpu().numpy()
        # M1 drift over the client's normal stream (chunked into `rounds`), count drift events
        s = DriftSentinel(ref_mode="previous", warmup=2, min_threshold=0.6, min_gap=1, seed=seed)
        chunks = torch.chunk(cl_train[ci], rounds)
        de = sum(int(s.update(ch).is_drift) for ch in chunks if len(ch) > 0)
        drift_events[ci] = de

    # M4 drift-aware clustering of clients by concept signature
    sig = np.stack([cl_sig[ci] for ci in clients])
    G = min(G, len(clients))
    km = KMeans(n_clusters=G, n_init=5, random_state=seed).fit(sig)
    cluster_of = {ci: int(km.labels_[i]) for i, ci in enumerate(clients)}

    # banks per config
    global_proto = torch.cat([cl_proto[ci] for ci in clients], 0)
    group_proto = {g: torch.cat([cl_proto[ci] for ci in clients if cluster_of[ci] == g], 0)
                   for g in set(cluster_of.values())}
    cent_budget = c.get("centralized_budget", len(clients) * P)
    idx = torch.randperm(tr.shape[0])[:cent_budget]
    centralized_bank = tr[idx]                                  # raw normals (data-sharing)

    def er_local_bank(ci):
        b = c.get("er_budget", P)
        idx = torch.randperm(cl_train[ci].shape[0])[:b]
        return cl_train[ci][idx]

    configs = {
        "centralized_knn": lambda ci: centralized_bank,
        "local_proto": lambda ci: cl_proto[ci],
        "fedavg_proto": lambda ci: global_proto,
        "fed_sentinel": lambda ci: group_proto[cluster_of[ci]],
        "er_local": lambda ci: er_local_bank(ci),
    }

    results = {}
    for name, bank_fn in configs.items():
        per_client, all_scores, all_labels = {}, [], []
        for ci in clients:
            sc = _knn_scores(cl_test[ci], bank_fn(ci), k)
            auc, ap = _auc_ap(sc, cl_lab[ci])
            per_client[ci] = {"auc": auc, "ap": ap, "n": int(len(cl_lab[ci]))}
            all_scores.append(sc); all_labels.append(cl_lab[ci])
        agg_auc, agg_ap = _auc_ap(np.concatenate(all_scores), np.concatenate(all_labels))
        vals = [v["auc"] for v in per_client.values() if not np.isnan(v["auc"])]
        results[name] = {"aggregate_auc": agg_auc, "aggregate_ap": agg_ap,
                         "mean_per_camera_auc": float(np.mean(vals)),
                         "per_client": per_client}
        log.info("  %-16s aggregate AUC=%.3f  mean-per-camera AUC=%.3f",
                 name, agg_auc, results[name]["mean_per_camera_auc"])

    # efficiency: communication (transmissions) + memory footprint
    comm_fedavg = len(clients) * rounds                       # every client, every round
    comm_fed_sentinel = sum(1 + drift_events[ci] for ci in clients)  # round-0 + drift events
    proto_bytes = int(global_proto.shape[0] * global_proto.shape[1] * 4)
    raw_bytes = int(tr.shape[0] * tr.shape[1] * 4)
    efficiency = {
        "comm_fedavg_transmissions": comm_fedavg,
        "comm_fed_sentinel_transmissions": comm_fed_sentinel,
        "comm_reduction": 1.0 - comm_fed_sentinel / max(1, comm_fedavg),
        "drift_events_per_client": drift_events,
        "memory_prototypes_bytes": proto_bytes,
        "memory_raw_normals_bytes": raw_bytes,
        "memory_compression": raw_bytes / max(1, proto_bytes),
        "privacy": "historical prototype and drift transmissions; no end-to-end privacy guarantee established by this arm",
    }

    result = {"run_id": run_id, "module": "M4_aggregation", "phase": 8, "dataset": "shanghaitech",
              "setting": "federated surveillance (13 scene-clients), unsupervised continual anomaly, frame-level AUC",
              "n_clients": len(clients), "clients": clients, "protos_per_client": P, "k": k,
              "groups": G, "cluster_of": cluster_of, "rounds": rounds,
              "results": {n: {kk: v[kk] for kk in ("aggregate_auc", "aggregate_ap", "mean_per_camera_auc")}
                          for n, v in results.items()},
              "per_client": {n: results[n]["per_client"] for n in results},
              "efficiency": efficiency,
              "notes": "all configs use identical ShanghaiTech ResNet-18 features; centralized_knn shares RAW data (upper bound, not private); federated configs share only compressed prototypes. CAVEAT: frozen features + kNN head favor replay/memory methods; compare SENTINEL most seriously vs er_local. Not comparable to specialised VAD SOTA."}
    rp = RunPaths(module="M4_aggregation", run_id=run_id).make()
    rp.write_metrics(result)
    log.info("FED-SURV: fed_sentinel agg AUC=%.3f vs centralized %.3f local %.3f fedavg %.3f er_local %.3f | comm %d->%d (-%.0f%%) | mem x%.0f",
             results["fed_sentinel"]["aggregate_auc"], results["centralized_knn"]["aggregate_auc"],
             results["local_proto"]["aggregate_auc"], results["fedavg_proto"]["aggregate_auc"],
             results["er_local"]["aggregate_auc"], comm_fedavg, comm_fed_sentinel,
             100 * efficiency["comm_reduction"], efficiency["memory_compression"])
    print(json.dumps(result, indent=2))
    return result
