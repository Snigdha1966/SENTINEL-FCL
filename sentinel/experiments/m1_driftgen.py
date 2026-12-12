"""P0-3: drift-type generalization of the M1 Drift Sentinel.

The Phase-3 benchmark (m1_drift.py) uses ABRUPT class switches only. Reviewers noted this
contradicts the "gradual drift" claim. This runner builds FOUR drift types from cached CORe50
features and measures drift-detection F1 + latency for each, on >=10 independently generated
scenarios (seeds), for the canonical two-window-MMD detector and the prototype-distance ablation:

  abrupt    - concatenated pure-concept blocks; boundary = change point (the old benchmark).
  gradual   - between concepts, a transition window where features are convex-mixed
              (1-a)*featA + a*featB with a ramping 0->1; change point at transition start,
              detection tolerance widened to cover the ramp.
  recurring - concept order REVISITS earlier concepts (return to a previously-seen concept);
              tests whether the detector fires on returns (MMD should; prototype-distance may not).
  covariate - SAME labels throughout, but a piecewise covariate transform of the features
              (per-segment diagonal gain + bias) shifts the distribution; boundary = change point.

Each seed randomizes: concept identities/order, change points (block sizes jittered), and — for
gradual/covariate — the ramp/transform parameters. F1 is bounded at 1.0, so we report a bootstrap
percentile 95% CI and the per-seed range, never a symmetric +/- that could exceed 1.0.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from omegaconf import DictConfig

from sentinel.data.stream import FeatureCache
from sentinel.eval.drift import evaluate_drift_detection
from sentinel.modules.m1_drift_sentinel import DriftSentinel
from sentinel.modules.m3_prototype_memory import PrototypeMemory
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger


def _pool(cache, label_key):
    labels = cache.labels(label_key)
    concepts = sorted(labels.unique().tolist())
    idx_by_c = {c: torch.nonzero(labels == c, as_tuple=True)[0] for c in concepts}
    return concepts, idx_by_c


def _sample(idx_by_c, c, k, g):
    rows = idx_by_c[c]
    return rows[torch.randint(len(rows), (k,), generator=g)]


def _windows_from_rows(emb, rows_seq):
    """rows_seq: list of 1-D LongTensors (each length W) -> list of (W,D) feature windows."""
    return [emb[r] for r in rows_seq]


def build_stream(drift_type, emb, cache, label_key, W, n_concepts, blocks_per_concept,
                 grad_windows, seed):
    """Return (windows[list (W,D)], wlab[list (W,)], true_cps[list window-idx], tol_extra)."""
    concepts, idx_by_c = _pool(cache, label_key)
    g = torch.Generator().manual_seed(seed)
    order = [concepts[i] for i in torch.randperm(len(concepts), generator=g).tolist()][:n_concepts]

    windows, wlab, cps, tol_extra = [], [], [], 0

    if drift_type in ("abrupt", "covariate"):
        if drift_type == "covariate":
            # Keep the actual feature-source category fixed, not just its label.
            order = [order[0]] * len(order)
        widx = 0
        # per-concept covariate transforms (identity for abrupt)
        for i, c in enumerate(order):
            nb = blocks_per_concept + int(torch.randint(-2, 3, (1,), generator=g))  # jitter block length
            nb = max(4, nb)
            if drift_type == "covariate":
                D = emb.shape[1]
                gain = (1.0 + 0.6 * (torch.rand(D, generator=g) - 0.5)).to(emb.device)  # per-dim gain [0.7,1.3]
                bias = (0.3 * (torch.rand(D, generator=g) - 0.5)).to(emb.device)
            if i > 0:
                cps.append(widx)
            # covariate: keep the SAME concept label across the whole stream (label 0) so only
            # the feature distribution drifts; abrupt: the concept id is the (changing) content.
            for _ in range(nb):
                r = _sample(idx_by_c, c, W, g)
                w = emb[r].clone()
                if drift_type == "covariate":
                    w = w * gain + bias
                windows.append(w)
                wlab.append(torch.full((W,), int(c)))
                widx += 1

    elif drift_type == "recurring":
        # revisit earlier concepts: draw the block sequence from a small pool WITH repeats
        pool = order[: max(3, n_concepts // 2)]
        seq_len = n_concepts + n_concepts // 2
        seq = [pool[int(torch.randint(len(pool), (1,), generator=g))] for _ in range(seq_len)]
        # ensure no two consecutive identical (a change must be a real switch)
        for j in range(1, len(seq)):
            if seq[j] == seq[j - 1]:
                seq[j] = pool[(pool.index(seq[j]) + 1) % len(pool)]
        widx = 0
        for i, c in enumerate(seq):
            nb = max(4, blocks_per_concept + int(torch.randint(-2, 3, (1,), generator=g)))
            if i > 0:
                cps.append(widx)
            for _ in range(nb):
                r = _sample(idx_by_c, c, W, g)
                windows.append(emb[r]); wlab.append(torch.full((W,), int(c))); widx += 1

    elif drift_type == "gradual":
        widx = 0
        for i, c in enumerate(order):
            nb = max(4, blocks_per_concept + int(torch.randint(-2, 3, (1,), generator=g)))
            for _ in range(nb):
                r = _sample(idx_by_c, c, W, g)
                windows.append(emb[r]); wlab.append(torch.full((W,), int(c))); widx += 1
            if i < len(order) - 1:
                cps.append(widx)                       # transition STARTS here
                nc = order[i + 1]
                for k in range(grad_windows):
                    a = (k + 1) / (grad_windows + 1)
                    ra = _sample(idx_by_c, c, W, g); rb = _sample(idx_by_c, nc, W, g)
                    windows.append((1 - a) * emb[ra] + a * emb[rb])   # feature-space interpolation
                    wlab.append(torch.full((W,), int(c if a < 0.5 else nc))); widx += 1
        tol_extra = grad_windows                       # allow detection anywhere in the ramp
    else:
        raise ValueError(drift_type)

    return windows, wlab, cps, tol_extra


@torch.no_grad()
def _detect(windows, wlab, true_cps, tol, ref_mode, m1, feat_dim, n_classes, device, seed):
    set_seed(seed)
    s = DriftSentinel(quantile=m1.get("quantile", 0.95), warmup=m1.get("warmup", 20),
                      min_threshold=m1.get("min_threshold", 0.6), ref_mode=ref_mode,
                      min_gap=m1.get("min_gap", 3), adapt_reference=m1.get("adapt_reference", True),
                      seed=seed)
    mem = (PrototypeMemory(feat_dim, budget=m1.get("proto_budget", 40),
                           per_concept=m1.get("per_concept", 2), device=device)
           if ref_mode == "prototypes" else None)
    detected = []
    for t, (win, y) in enumerate(zip(windows, wlab)):
        win = win.to(device)
        protos = mem.P if mem is not None else None
        r = s.update(win, prototypes=protos)
        if r.is_drift:
            detected.append(t)
        if mem is not None:
            mem.update(win, y.to(device), allow_grow=r.is_drift)
    sc = evaluate_drift_detection(detected, true_cps, tol=tol)
    return sc.f1, sc.mean_latency


def _boot_ci(vals, n_boot=10000, seed=0):
    v = np.asarray([x for x in vals if not np.isnan(x)], float)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    m1 = cfg.m1d
    seeds = list(m1.get("seeds", list(range(10))))
    label_key = m1.get("label_key", "category")
    cache = FeatureCache.load(f"{cfg.paths.cache}/{m1.dataset}/{cfg.backbone.name}")
    emb = cache.embeddings.to(device).float()
    n_classes = int(cache.labels(label_key).max()) + 1
    W = m1.get("window", 256)
    types = list(m1.get("drift_types", ["abrupt", "gradual", "recurring", "covariate"]))
    detectors = list(m1.get("detectors", ["previous", "prototypes"]))
    tol = m1.get("tol", 2)

    out = {}
    for dtype in types:
        for det in detectors:
            f1s, lats = [], []
            for seed in seeds:
                windows, wlab, cps, tol_extra = build_stream(
                    dtype, emb, cache, label_key, W, m1.get("n_concepts", 10),
                    m1.get("blocks_per_concept", 20), m1.get("grad_windows", 6), seed)
                f1, lat = _detect(windows, wlab, cps, tol + tol_extra, det, m1,
                                  cache.feat_dim, n_classes, device, seed)
                f1s.append(f1); lats.append(lat)
            f1a = np.array(f1s); lo, hi = _boot_ci(f1s)
            key = f"{dtype}/{'MMD' if det == 'previous' else 'proto'}"
            out[key] = {"drift_type": dtype, "detector": det, "n_scenarios": len(seeds),
                        "f1_mean": float(f1a.mean()), "f1_ci95_boot": [lo, hi],
                        "f1_range": [float(f1a.min()), float(f1a.max())],
                        "f1_per_seed": [round(x, 4) for x in f1s],
                        "latency_mean_windows": float(np.nanmean(lats))}
            log.info("  %-22s F1=%.3f [%.3f,%.3f] range[%.2f,%.2f] lat=%.2fw",
                     key, f1a.mean(), lo, hi, f1a.min(), f1a.max(), np.nanmean(lats))

    result = {"run_id": run_id, "module": "M1_drift_sentinel", "phase": 3, "dataset": m1.dataset,
              "window": W, "seeds": seeds, "n_scenarios": len(seeds), "drift_types": types,
              "results": out,
              "notes": "P0-3 drift-type generalization. F1 bounded at 1.0 -> bootstrap percentile CI + "
                       "per-seed range (never symmetric +/-). gradual = feature-interpolation ramp "
                       "(tol widened by grad_windows); recurring = concept revisits; covariate = "
                       "per-segment diagonal gain+bias on features, labels fixed."}
    rp = RunPaths(module="M1_drift_sentinel", run_id=run_id).make()
    rp.write_metrics(result)
    print(json.dumps(result, indent=2))
    return result
