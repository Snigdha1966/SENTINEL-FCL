"""Legacy prototype Gaussian-noise/attack diagnostic; NOT an established DP mechanism.

The 2/mean-cluster-size scale is not a sensitivity proof for data-dependent KMeans.
The legacy epsilon knob therefore sets noise strength only; it is not a certified
privacy budget. Repeated releases, clustering and timing are not accounted for.
Train-vs-test-normal attack measurements can also confound membership with dataset
shift. Other channels are not attacked by this runner and must not be filled with
hardcoded chance values. A measured AUC near .5 never proves absence of leakage.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from sklearn.metrics import roc_auc_score

from sentinel.experiments.m9_fedanomaly import _auc_ap, _kmeans_protos, _knn_scores, _norm, _scene_map
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger


def _mia_auc(member_d, nonmember_d):
    """Distance-based membership inference: closer to a prototype -> more likely a member."""
    y = np.r_[np.ones(len(member_d)), np.zeros(len(nonmember_d))]
    s = -np.r_[member_d, nonmember_d]          # higher score (smaller distance) -> predict member
    return float(roc_auc_score(y, s))


def _boot_ci(fn, *arrs, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        rs = [a[rng.integers(0, len(a), len(a))] for a in arrs]
        vals.append(fn(*rs))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m7p
    seed = c.get("seed", 0)
    set_seed(seed)
    cache = Path(cfg.paths.cache) / "shanghaitech" / cfg.backbone.name
    tr = _norm(torch.load(cache / "train_emb.pt", map_location="cpu").to(device).float())
    te = _norm(torch.load(cache / "test_emb.pt", map_location="cpu").to(device).float())
    tel = torch.load(cache / "test_labels.pt", map_location="cpu").numpy()
    P, k = c.get("protos_per_client", 64), c.get("k", 5)
    n_clients = c.get("n_clients", 13)

    # Data-dependent clustering; the legacy scale below has no established DP bound.
    idx = torch.randperm(tr.shape[0], generator=torch.Generator().manual_seed(seed))
    shards = torch.chunk(idx, n_clients)
    banks = [_kmeans_protos(tr[s], P, seed) for s in shards]
    bank = torch.cat(banks, 0)
    m_cluster = tr.shape[0] / bank.shape[0]                 # mean frames per prototype
    delta = 1e-5
    Delta2 = 2.0 / m_cluster                                # heuristic noise scale, NOT proven sensitivity

    # MIA sample: members = a train subset (held out of banks would be ideal; we use train frames),
    # non-members = test NORMAL frames (label 0). Distance = mean kNN distance to the bank.
    g = torch.Generator().manual_seed(seed + 1)
    mem = tr[torch.randperm(tr.shape[0], generator=g)[:4000]]
    non = te[torch.tensor(tel == 0)][:4000]

    rows, sc_all, lab_all = [], None, None
    for eps in c.get("epsilons", [1, 2, 4, 8, 1e9]):
        sigma = 0.0 if eps >= 1e9 else Delta2 * math.sqrt(2 * math.log(1.25 / delta)) / eps
        noise = torch.normal(0.0, sigma, size=bank.shape, generator=torch.Generator().manual_seed(seed + 7),
                             ) if sigma > 0 else torch.zeros_like(bank.cpu())
        nb = bank + noise.to(device)
        auc, _ = _auc_ap(_knn_scores(te, nb, k), tel)                    # utility
        md = _knn_scores(mem, nb, k); nd = _knn_scores(non, nb, k)       # MIA distances
        mia = _mia_auc(md, nd)
        lo, hi = _boot_ci(lambda a, b: _mia_auc(a, b), md, nd, seed=seed)
        rows.append({"legacy_epsilon_noise_parameter": None if eps >= 1e9 else eps, "sigma": float(sigma),
                     "certified_dp_epsilon": None,
                     "anomaly_auc": float(auc), "mia_auc": float(mia),
                     "mia_ci95": [float(lo), float(hi)]})
        log.info("  eps=%-6s sigma=%.4f  anomaly_AUC=%.3f  proto-channel MIA_AUC=%.3f [%.3f,%.3f]",
                 "inf" if eps >= 1e9 else eps, sigma, auc, mia, lo, hi)

    result = {"run_id": run_id, "module": "eval", "phase": 7, "dataset": "shanghaitech",
              "protos_per_client": P, "n_clients": n_clients, "mean_cluster_size": round(m_cluster, 1),
              "heuristic_2_over_mean_cluster_size": float(Delta2), "legacy_delta_noise_parameter": delta,
              "formal_dp_guarantee_established": False,
              "privacy_composition_accounted": False,
              "prototype_channel": rows,
              "reference_channels": {
                  "model_update_mia_auc": None,
                  "drift_bit_mia_auc": None,
                  "measured_in_this_run": False,
                  "note": "Not evaluated by this runner; use independently verified attack artifacts if available."},
              "notes": "Heuristic Gaussian noise diagnostic, not certified DP. No sensitivity proof for "
                       "data-dependent clustering or composed protocol. Attack compares training members "
                       "with test normals and can be confounded by distribution shift. No other-channel "
                       "attack values are measured here."}
    rp = RunPaths(module="eval", run_id=run_id).make()
    rp.write_metrics(result)
    print(json.dumps(result, indent=2))
    return result
