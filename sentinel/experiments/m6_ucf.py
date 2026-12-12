"""Phase 8/sprint: M6 unsupervised anomaly detection on UCF-Crime (I3D features).

CONSTRAINTS honored:
 - ALL methods (SENTINEL + baselines) use the IDENTICAL I3D feature set on this dataset.
 - SENTINEL's head is UNSUPERVISED, so we compare ONLY against UNSUPERVISED baselines here.
   This is NOT the weakly-supervised MIL protocol and is NOT comparable to MIL SOTA (stated).

Protocol: train normality on normal-only training clips; score each test clip by the method;
expand clip score x16 to frames; frame-level AUC/AP vs the reconstructed standard GT.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig

from sentinel.eval.anomaly import anomaly_scores_metrics
from sentinel.modules.m6_anomaly_head import ContinualAnomalyHead
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger

CLIP_FRAMES = 16


def _norm(x):
    return x / (x.norm(dim=1, keepdim=True) + 1e-8)


def _frame_metrics(clip_scores, frame_labels):
    frame_scores = np.repeat(clip_scores, CLIP_FRAMES)
    n = min(len(frame_scores), len(frame_labels))
    return anomaly_scores_metrics(frame_scores[:n], frame_labels[:n])


def _gaussian_scores(train, test, device, sample=20000):
    idx = torch.randperm(train.shape[0], device=device)[:sample]
    mu = train[idx].mean(0)
    xc = train[idx] - mu
    cov = (xc.T @ xc) / xc.shape[0] + 1e-3 * torch.eye(train.shape[1], device=device)
    prec = torch.linalg.inv(cov)
    d = test - mu
    return torch.einsum("nd,de,ne->n", d, prec, d).cpu().numpy()  # Mahalanobis^2


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m6u
    cache = Path(cfg.paths.datasets) / "ucf_crime" / "cache"
    train = _norm(torch.load(cache / "train_emb.pt", map_location="cpu").to(device).float())
    test = _norm(torch.load(cache / "test_emb.pt", map_location="cpu").to(device).float())
    labels = torch.load(cache / "test_frame_labels.pt", map_location="cpu").numpy()
    log.info("UCF I3D: train=%d test=%d clips; anomalous frames=%d/%d",
             train.shape[0], test.shape[0], int(labels.sum()), len(labels))

    budget, k = c.get("budget", 5000), c.get("k", 5)
    seeds = list(c.get("seeds", [0, 1, 2]))
    fd = train.shape[1]

    def m6(mode, seed):
        set_seed(seed)
        head = ContinualAnomalyHead(fd, memory_size=budget, k=k, mode="reservoir", device=device, seed=seed)
        if mode == "offline":
            head.fit_offline(train)
        else:
            head.mode = "reservoir" if mode == "continual" else "recent"
            head.fit_stream(train)
        return _frame_metrics(head.score(test).numpy(), labels)

    results = {}
    for mode in ("offline", "continual", "recency"):
        aucs, aps = [], []
        for s in seeds:
            m = m6(mode, s); aucs.append(m["auc"]); aps.append(m["ap"])
        results[f"sentinel_{mode}"] = {"auc": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
                                       "ap": float(np.mean(aps))}
        log.info("  sentinel_%-9s AUC=%.3f AP=%.3f", mode, results[f"sentinel_{mode}"]["auc"],
                 results[f"sentinel_{mode}"]["ap"])

    # unsupervised baselines (identical I3D features)
    set_seed(0)
    gm = _frame_metrics(_gaussian_scores(train, test, device), labels)
    results["gaussian_mahalanobis"] = {"auc": gm["auc"], "ap": gm["ap"]}
    log.info("  gaussian_mahalanobis AUC=%.3f AP=%.3f", gm["auc"], gm["ap"])
    # distance-to-normal-mean (simplest unsupervised baseline)
    mu = train.mean(0)
    dm = _frame_metrics(((test - mu).norm(dim=1)).cpu().numpy(), labels)
    results["dist_to_mean"] = {"auc": dm["auc"], "ap": dm["ap"]}
    log.info("  dist_to_mean         AUC=%.3f AP=%.3f", dm["auc"], dm["ap"])

    result = {"run_id": run_id, "module": "M6_anomaly_head", "phase": 8, "dataset": "ucf_crime",
              "backbone": "i3d", "protocol": "UNSUPERVISED frame-level AUC (NOT weakly-supervised MIL; not comparable to MIL SOTA)",
              "budget": budget, "k": k, "seeds": seeds, "n_anom_test_videos": 140,
              "results": results,
              "notes": "all methods use the identical I3D features; SENTINEL head is unsupervised so only unsupervised baselines are compared; MIL SOTA (Sultani et al. ~0.75-0.85 AUC) uses video-level anomaly labels -- a DIFFERENT, stronger-supervision protocol, reported only as prose context, never in this table."}
    rp = RunPaths(module="M6_anomaly_head", run_id=run_id).make()
    rp.write_metrics(result)
    log.info("M6 UCF: sentinel continual AUC=%.3f vs offline %.3f recency %.3f | gaussian %.3f",
             results["sentinel_continual"]["auc"], results["sentinel_offline"]["auc"],
             results["sentinel_recency"]["auc"], results["gaussian_mahalanobis"]["auc"])
    print(json.dumps(result, indent=2))
    return result
