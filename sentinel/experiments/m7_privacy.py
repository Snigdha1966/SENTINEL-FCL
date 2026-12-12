"""Phase 7 runner: privacy (DP on drift scalar + Opacus DP-SGD + membership inference).

Reports the privacy/utility trade-off:
  A) DP noise on the emitted drift score d  -> (epsilon, drift-detection F1)
  B) Opacus DP-SGD on the classifier update -> (epsilon, avg test accuracy)
  C) Membership-inference attack AUC, non-private vs DP model.

All on CORe50 cached features. GPU-only.
"""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.utils.data import DataLoader, TensorDataset

from sentinel.data.stream import FeatureCache, class_incremental_split
from sentinel.eval.drift import evaluate_drift_detection
from sentinel.eval.privacy import gaussian_epsilon, membership_inference_auc
from sentinel.experiments.m1_drift import build_synthetic_stream
from sentinel.modules.m1_drift_sentinel import DriftSentinel
from sentinel.modules.m2_online_learner import OnlineLearner
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger


def _drift_dp_sweep(cache, emb, device, sigmas, seed, log):
    labels = cache.labels("category")
    concepts = sorted(labels.unique().tolist())
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(concepts), generator=g).tolist()
    order = [concepts[i] for i in perm]
    W = 256
    row_idx, change_frames = build_synthetic_stream(cache, order, 20 * W, "category",
                                                    shuffle_within=True, seed=seed)
    n_windows = len(row_idx) // W
    true_cps = sorted({cf // W for cf in change_frames})
    out = []
    for sigma in sigmas:
        s = DriftSentinel(ref_mode="previous", warmup=20, min_threshold=0.6, min_gap=3,
                          dp_sigma=sigma, detect_on_dp=(sigma > 0), seed=seed)
        detected = []
        for t in range(n_windows):
            r = s.update(emb[row_idx[t * W:(t + 1) * W]])
            if r.is_drift:
                detected.append(t)
        sc = evaluate_drift_detection(detected, true_cps, tol=2)
        eps = gaussian_epsilon(sigma)
        out.append({"dp_sigma": sigma, "epsilon": eps, "drift_f1": sc.f1,
                    "precision": sc.precision, "recall": sc.recall})
        log.info("  drift DP: sigma=%.3f eps=%.2f F1=%.3f", sigma, eps, sc.f1)
    return out


def _make_iid_split(cache, emb, device, seed, fit_frac=0.6):
    """Random i.i.d. split into a FIT set (used to train) and a same-distribution
    HOLDOUT (never trained). Same-distribution is essential for a clean membership
    test: members vs non-members must differ ONLY in training exposure, not domain."""
    labels = cache.labels("category").to(device).long()
    n = len(cache)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    k = int(n * fit_frac)
    fit, hold = perm[:k], perm[k:]
    return emb[fit], labels[fit], emb[hold], labels[hold]


def _train_plain(feat_dim, n_classes, xtr, ytr, xte, yte, device, epochs, lr, bs, seed):
    set_seed(seed)
    model = OnlineLearner(feat_dim, n_classes, use_adapter=False).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    loader = DataLoader(TensorDataset(xtr, ytr), batch_size=bs, shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
    return model, _accuracy(model, xte, yte)


def _train_dp(feat_dim, n_classes, xtr, ytr, xte, yte, device, epochs, lr, bs, target_eps, seed):
    from opacus import PrivacyEngine
    set_seed(seed)
    model = OnlineLearner(feat_dim, n_classes, use_adapter=False).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    loader = DataLoader(TensorDataset(xtr, ytr), batch_size=bs, shuffle=True)
    pe = PrivacyEngine()
    model, opt, loader = pe.make_private_with_epsilon(
        module=model, optimizer=opt, data_loader=loader, epochs=epochs,
        target_epsilon=target_eps, target_delta=1e-5, max_grad_norm=1.0)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
    achieved = pe.get_epsilon(1e-5)
    return model, _accuracy(model, xte, yte), achieved


@torch.no_grad()
def _accuracy(model, x, y, batch=8192) -> float:
    model.eval()
    correct = 0
    for s in range(0, len(x), batch):
        correct += int((model(x[s:s + batch]).argmax(1) == y[s:s + batch]).sum())
    return correct / len(x)


@torch.no_grad()
def _true_class_conf(model, x, y, batch=8192):
    model.eval()
    out = []
    for s in range(0, len(x), batch):
        p = torch.softmax(model(x[s:s + batch]), dim=1)
        out.append(p[torch.arange(len(p)), y[s:s + batch]].cpu())
    return torch.cat(out).numpy()


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m7
    seed = cfg.get("seed", 0)
    set_seed(seed)
    cache = FeatureCache.load(f"{cfg.paths.cache}/{c.dataset}/{cfg.backbone.name}")
    emb = cache.embeddings.to(device).float()
    n_classes = int(cache.labels("category").max()) + 1

    log.info("Phase 7A: DP noise on drift scalar")
    drift_dp = _drift_dp_sweep(cache, emb, device, list(c.dp_sigmas), seed, log)

    log.info("Phase 7B: Opacus DP-SGD sweep")
    xtr, ytr, xte, yte = _make_iid_split(cache, emb, device, seed)
    epochs, lr, bs = c.get("epochs", 5), c.get("lr", 0.5), c.get("batch_size", 512)
    plain_model, plain_acc = _train_plain(cache.feat_dim, n_classes, xtr, ytr, xte, yte,
                                          device, epochs, lr, bs, seed)
    dpsgd = [{"target_epsilon": None, "achieved_epsilon": float("inf"), "avg_acc": plain_acc, "dp": False}]
    dp_models = {}
    for te_eps in c.target_epsilons:
        m, acc, ach = _train_dp(cache.feat_dim, n_classes, xtr, ytr, xte, yte,
                                device, epochs, lr, bs, te_eps, seed)
        dpsgd.append({"target_epsilon": te_eps, "achieved_epsilon": ach, "avg_acc": acc, "dp": True})
        dp_models[te_eps] = m
        log.info("  DP-SGD: target_eps=%.1f achieved=%.2f acc=%.3f", te_eps, ach, acc)

    log.info("Phase 7C: membership inference")
    n_mia = min(c.get("mia_samples", 5000), len(xtr), len(xte))
    mem_x, mem_y = xtr[:n_mia], ytr[:n_mia]
    non_x, non_y = xte[:n_mia], yte[:n_mia]
    mia = {"non_private": membership_inference_auc(
        _true_class_conf(plain_model, mem_x, mem_y), _true_class_conf(plain_model, non_x, non_y))}
    dp_eps_for_mia = min(dp_models) if dp_models else None
    if dp_eps_for_mia is not None:
        m = dp_models[dp_eps_for_mia]
        mia[f"dp_eps~{dp_eps_for_mia}"] = membership_inference_auc(
            _true_class_conf(m, mem_x, mem_y), _true_class_conf(m, non_x, non_y))

    result = {
        "run_id": run_id, "module": "M1_drift_sentinel", "phase": 7,
        "dataset": c.dataset, "n_classes": n_classes,
        "drift_dp_sweep": drift_dp,
        "dpsgd_sweep": dpsgd,
        "membership_inference": mia,
        "notes": "drift epsilon is per-release Gaussian (Delta=1, conservative); DP-SGD epsilon from Opacus RDP accountant (delta=1e-5); DP-SGD is a linear probe on frozen features; utility+MIA use an i.i.d. fit/holdout split (members vs non-members differ only in training exposure).",
    }
    rp = RunPaths(module="M1_drift_sentinel", run_id=run_id).make()
    rp.write_metrics(result)
    log.info("Phase 7 done. non-private acc=%.3f; DP-SGD @eps=%s; MIA(non-private) eff-AUC=%.3f",
             plain_acc, [round(d["achieved_epsilon"], 2) for d in dpsgd if d["dp"]],
             mia["non_private"]["auc_effective"])
    print(json.dumps(result, indent=2))
    return result
