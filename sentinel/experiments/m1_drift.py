"""Phase 3 runner: validate the M1 Drift Sentinel on injected synthetic drift.

Build a stream by concatenating fixed-size blocks of distinct CORe50 concepts
(categories) in a shuffled order; the block boundaries are the ground-truth change
points. Feed the stream to the DriftSentinel window-by-window and check that the
bounded score d spikes at boundaries (measured by drift-detection F1 + latency).
"""
from __future__ import annotations

import json

import numpy as np
import torch
from omegaconf import DictConfig

from sentinel.data.stream import FeatureCache
from sentinel.eval.drift import evaluate_drift_detection
from sentinel.modules.m1_drift_sentinel import DriftSentinel
from sentinel.modules.m2_online_learner import OnlineLearner, online_update
from sentinel.modules.m3_prototype_memory import PrototypeMemory
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger


def build_synthetic_stream(
    cache: FeatureCache, concept_order, frames_per_concept, label_key,
    shuffle_within: bool = True, seed: int = 0,
):
    """Concatenate fixed-size concept blocks; boundaries are ground-truth change points.

    With shuffle_within=True each block is an i.i.d. sample of that concept's
    distribution (removing within-concept sub-drift like CORe50 session changes), so
    the distribution changes ONLY at block boundaries -- the clean detector benchmark.
    """
    labels = cache.labels(label_key)
    g = torch.Generator().manual_seed(seed)
    blocks, starts, n = [], [], 0
    for i, c in enumerate(concept_order):
        rows = torch.nonzero(labels == c, as_tuple=True)[0]
        if shuffle_within:
            rows = rows[torch.randperm(len(rows), generator=g)]
        rows = rows[:frames_per_concept]
        if i > 0:
            starts.append(n)  # change point = first frame index of a new concept
        blocks.append(rows)
        n += len(rows)
    return torch.cat(blocks), starts


def _detect(emb, row_idx, wlab, W, n_windows, true_cps, tol, ref_mode, ent_weight,
            m1, feat_dim, n_classes, device, seed):
    """One detection pass with a given signal config, as a mini closed-loop:
    a prototype bank (M3, for ref_mode='prototypes') and an online classifier (for the
    entropy signal) evolve alongside the DriftSentinel. Returns (F1, latency, d@cp, d@else)."""
    set_seed(seed)
    s = DriftSentinel(quantile=m1.get("quantile", 0.95), warmup=m1.get("warmup", 20),
                      ent_weight=ent_weight, min_threshold=m1.get("min_threshold", 0.6),
                      ref_mode=ref_mode, min_gap=m1.get("min_gap", 3),
                      adapt_reference=m1.get("adapt_reference", True), seed=seed)
    mem = (PrototypeMemory(feat_dim, budget=m1.get("proto_budget", 40),
                           per_concept=m1.get("per_concept", 2), device=device)
           if ref_mode == "prototypes" else None)
    model = opt = None
    if ent_weight > 0:
        model = OnlineLearner(feat_dim, n_classes).to(device)
        opt = torch.optim.SGD(model.parameters(), lr=5e-4, momentum=0.9)

    d_series, detected = [], []
    for t in range(n_windows):
        sel = row_idx[t * W:(t + 1) * W]
        win = emb[sel]
        y = wlab[t * W:(t + 1) * W]
        logits = model(win) if model is not None else None   # prequential: before training
        protos = mem.P if mem is not None else None
        r = s.update(win, logits=logits, prototypes=protos)
        d_series.append(r.d)
        if r.is_drift:
            detected.append(t)
        if mem is not None:
            mem.update(win, y, allow_grow=r.is_drift)          # M3 grows on drift
        if model is not None:
            online_update(model, opt, win, y, steps=1)         # entropy classifier learns online
    sc = evaluate_drift_detection(detected, true_cps, tol=tol)
    cp_set = {cp + k for cp in true_cps for k in range(0, tol + 1)}
    dcp = [d_series[t] for t in range(n_windows) if t in cp_set]
    dele = [d_series[t] for t in range(n_windows) if t not in cp_set and t > s.warmup]
    return (sc.f1, sc.mean_latency, float(np.mean(dcp)) if dcp else float("nan"),
            float(np.mean(dele)) if dele else float("nan"))


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    m1 = cfg.m1
    seeds = list(m1.get("seeds", [0, 1, 2, 3, 4]))
    label_key = m1.get("label_key", "category")
    cache = FeatureCache.load(f"{cfg.paths.cache}/{m1.dataset}/{cfg.backbone.name}")
    emb = cache.embeddings.to(device).float()
    labels = cache.labels(label_key)
    n_classes = int(labels.max()) + 1
    W = m1.get("window", 256)
    ent_w = m1.get("ent_weight", 0.3)

    # signal configs: (name, ref_mode, entropy_weight)
    configs = [
        ("mmd_only (prev-window, was 0.939)", "previous", 0.0),
        ("mmd + entropy", "previous", ent_w),
        ("prototypes only (M1<->M3)", "prototypes", 0.0),
        ("prototypes + entropy (fused d)", "prototypes", ent_w),
    ]
    agg = {name: {"f1": [], "lat": [], "dcp": [], "dele": []} for name, _, _ in configs}

    for seed in seeds:
        set_seed(seed)
        all_concepts = sorted(labels.unique().tolist())
        g = torch.Generator().manual_seed(seed)
        order = [all_concepts[i] for i in torch.randperm(len(all_concepts), generator=g).tolist()]
        order = order[: m1.get("n_concepts", len(all_concepts))]
        row_idx, change_frames = build_synthetic_stream(
            cache, order, m1.get("blocks_per_concept", 20) * W, label_key,
            shuffle_within=m1.get("shuffle_within", True), seed=seed)
        wlab = labels[row_idx].to(device).long()
        n_windows = len(row_idx) // W
        true_cps = sorted({cf // W for cf in change_frames})
        tol = m1.get("tol", 2)
        for name, rm, ew in configs:
            f1, lat, dcp, dele = _detect(emb, row_idx, wlab, W, n_windows, true_cps, tol,
                                         rm, ew, m1, cache.feat_dim, n_classes, device, seed)
            agg[name]["f1"].append(f1); agg[name]["lat"].append(lat)
            agg[name]["dcp"].append(dcp); agg[name]["dele"].append(dele)

    def ms(v):
        v = [x for x in v if not np.isnan(x)]
        m = float(np.mean(v)) if v else float("nan")
        ci = 1.96 * float(np.std(v, ddof=1)) / (len(v) ** 0.5) if len(v) > 1 else 0.0
        return m, ci

    results = {}
    for name, _, _ in configs:
        f1m, f1c = ms(agg[name]["f1"]); latm, _ = ms(agg[name]["lat"])
        dcpm, _ = ms(agg[name]["dcp"]); delem, _ = ms(agg[name]["dele"])
        results[name] = {"f1_mean": f1m, "f1_ci95": f1c, "latency_mean": latm,
                         "d_at_change": dcpm, "d_elsewhere": delem}
        log.info("  %-38s F1=%.3f+/-%.3f lat=%.2fw d@cp=%.3f vs %.3f",
                 name, f1m, f1c, latm, dcpm, delem)

    result = {"run_id": run_id, "module": "M1_drift_sentinel", "phase": 3, "dataset": m1.dataset,
              "window": W, "ent_weight": ent_w, "seeds": seeds, "configs": results,
              "notes": "fused d = feature-distance (MMD to prev-window OR nearest-M3-prototype dist) convex-mixed with prediction entropy (ent_weight). prototypes mode couples M1<->M3."}
    rp = RunPaths(module="M1_drift_sentinel", run_id=run_id).make()
    rp.write_metrics(result)
    print(json.dumps(result, indent=2))
    return result
