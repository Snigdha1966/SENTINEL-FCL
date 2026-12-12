"""Phase 8 runner: M6 continual anomaly head on CUHK Avenue (RGB).

Unsupervised, CLAP-style anomaly head on the frozen backbone: a bounded memory bank
of NORMAL features (no anomaly labels in training); frame anomaly score = distance to
k nearest normal memory vectors. Made CONTINUAL via M3-style retention: normal frames
arrive as a single-pass stream and the bank is kept bounded.

Reports frame-level AUC + AP, and the continual ablation:
  offline   - uniform coreset of all normal features (upper bound)
  continual - reservoir retention (the M3 replay/retention analogue)
  recency   - FIFO (forgets early normals) -> shows why retention matters

Optional motion feature: per-video temporal delta |f_t - f_{t-1}| appended to the
appearance embedding (Avenue anomalies -- running/throwing -- are motion-based).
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


def _load(cache_dir: Path):
    tr = torch.load(cache_dir / "train_emb.pt", map_location="cpu")
    trm = torch.load(cache_dir / "train_meta.pt", map_location="cpu")
    te = torch.load(cache_dir / "test_emb.pt", map_location="cpu")
    tel = torch.load(cache_dir / "test_labels.pt", map_location="cpu")
    tem = torch.load(cache_dir / "test_meta.pt", map_location="cpu")
    return tr, trm, te, tel, tem


def _add_motion(emb, video):
    """Append per-video temporal delta |f_t - f_{t-1}| (0 at each video's first frame)."""
    delta = torch.zeros_like(emb)
    for v in video.unique().tolist():
        idx = torch.nonzero(video == v, as_tuple=True)[0]
        f = emb[idx]
        d = torch.zeros_like(f)
        d[1:] = (f[1:] - f[:-1]).abs()
        delta[idx] = d
    return torch.cat([emb, delta], dim=1)


def _prep(emb, video, use_motion, normalize):
    x = _add_motion(emb, video) if use_motion else emb.clone()
    if normalize:
        x = x / (x.norm(dim=1, keepdim=True) + 1e-8)
    return x


def _score_metrics(head, xte, labels):
    scores = head.score(xte).numpy()
    return anomaly_scores_metrics(scores, labels.numpy())


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m6
    dataset = c.get("dataset", "avenue")
    cache_dir = Path(cfg.paths.cache) / dataset / cfg.backbone.name
    tr, trm, te, tel, tem = _load(cache_dir)
    gk = "video" if "video" in trm else "clip"   # per-video (Avenue) or per-clip (ShanghaiTech)
    log.info("%s cache: train=%d test=%d (%d anomalous)", dataset, tr.shape[0], te.shape[0], int(tel.sum()))

    use_motion = c.get("use_motion", True)
    normalize = c.get("normalize", True)
    xtr = _prep(tr, trm[gk], use_motion, normalize).to(device)
    xte = _prep(te, tem[gk], use_motion, normalize).to(device)
    feat_dim = xtr.shape[1]
    budget, k = c.get("budget", 2000), c.get("k", 5)
    seeds = list(c.get("seeds", [0, 1, 2]))

    def run_mode(mode, seed):
        set_seed(seed)
        head = ContinualAnomalyHead(feat_dim, memory_size=budget, k=k, mode="reservoir",
                                    device=device, seed=seed)
        if mode == "offline":
            head.fit_offline(xtr)
        elif mode == "continual":
            head.mode = "reservoir"; head.fit_stream(xtr)
        elif mode == "recency":
            head.mode = "recent"; head.fit_stream(xtr)
        return _score_metrics(head, xte, tel)

    results = {}
    for mode in ("offline", "continual", "recency"):
        aucs, aps = [], []
        for seed in seeds:
            m = run_mode(mode, seed)
            aucs.append(m["auc"]); aps.append(m["ap"])
        results[mode] = {"auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
                         "ap_mean": float(np.mean(aps)), "ap_std": float(np.std(aps)),
                         "auc_seeds": [float(a) for a in aucs]}  # per-seed (paired sig. tests)
        log.info("  %-9s AUC=%.3f+/-%.3f AP=%.3f", mode, results[mode]["auc_mean"],
                 results[mode]["auc_std"], results[mode]["ap_mean"])

    # feature ablation: appearance-only vs appearance+motion (offline, seed 0)
    feat_abl = {}
    for motion in (False, True):
        set_seed(0)
        xa = _prep(tr, trm[gk], motion, normalize).to(device)
        xb = _prep(te, tem[gk], motion, normalize).to(device)
        head = ContinualAnomalyHead(xa.shape[1], memory_size=budget, k=k, device=device, seed=0)
        head.fit_offline(xa)
        feat_abl["motion" if motion else "appearance_only"] = _score_metrics(head, xb, tel)["auc"]

    result = {
        "run_id": run_id, "module": "M6_anomaly_head", "phase": 8, "dataset": dataset,
        "backbone": cfg.backbone.name, "use_motion": use_motion, "normalize": normalize,
        "budget": budget, "k": k, "seeds": seeds,
        "n_train": int(tr.shape[0]), "n_test": int(te.shape[0]), "n_anomalous": int(tel.sum()),
        "modes": results, "feature_ablation_auc": feat_abl,
        "notes": "frame-level AUC/AP on Avenue test; unsupervised (normal-only training); continual=reservoir retention (M3 replay analogue), recency=FIFO (forgets). CLAP-style frozen-feature kNN normality; global-frame features (no patch/optical-flow) so AUC is below specialised VAD SOTA.",
    }
    rp = RunPaths(module="M6_anomaly_head", run_id=run_id).make()
    rp.write_metrics(result)
    log.info("M6 Avenue: offline AUC=%.3f | continual AUC=%.3f | recency AUC=%.3f | motion helps: %.3f->%.3f",
             results["offline"]["auc_mean"], results["continual"]["auc_mean"], results["recency"]["auc_mean"],
             feat_abl["appearance_only"], feat_abl["motion"])
    print(json.dumps(result, indent=2))
    return result
