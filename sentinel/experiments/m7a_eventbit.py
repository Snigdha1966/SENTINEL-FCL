"""Phase 7A' runner: event-bit (thresholded drift) DP via randomized response,
side by side with the 7A continuous-scalar release.

Instead of releasing the continuous drift score d (Gaussian noise, sensitivity 1),
release only the THRESHOLDED drift bit is_drift in {0,1} via eps-LDP randomized
response (sensitivity = 1 bit). Question: is privacy-safe drift signalling viable
when only the event bit is released? Report drift-F1 vs epsilon for both mechanisms.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch
from omegaconf import DictConfig

from sentinel.data.stream import FeatureCache
from sentinel.eval.drift import evaluate_drift_detection
from sentinel.eval.privacy import gaussian_epsilon, randomized_response, rr_truth_prob
from sentinel.experiments.m1_drift import build_synthetic_stream
from sentinel.modules.m1_drift_sentinel import DriftSentinel
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger

DELTA = 1e-5


def _run_stream(cache, emb, seed, W=256):
    labels = cache.labels("category")
    concepts = sorted(labels.unique().tolist())
    g = torch.Generator().manual_seed(seed)
    order = [concepts[i] for i in torch.randperm(len(concepts), generator=g).tolist()]
    row_idx, change_frames = build_synthetic_stream(cache, order, 20 * W, "category",
                                                    shuffle_within=True, seed=seed)
    n_windows = len(row_idx) // W
    true_cps = sorted({cf // W for cf in change_frames})
    return row_idx, n_windows, true_cps, W


def _clean_bits(cache, emb, seed):
    row_idx, n_windows, true_cps, W = _run_stream(cache, emb, seed)
    s = DriftSentinel(ref_mode="previous", warmup=20, min_threshold=0.6, min_gap=3, seed=seed)
    bits, d_series = [], []
    for t in range(n_windows):
        r = s.update(emb[row_idx[t * W:(t + 1) * W]])
        bits.append(int(r.is_drift))
        d_series.append(r.d)
    return torch.tensor(bits), true_cps, row_idx, n_windows, W


def _continuous_f1(cache, emb, seed, sigma):
    row_idx, n_windows, true_cps, W = _run_stream(cache, emb, seed)
    s = DriftSentinel(ref_mode="previous", warmup=20, min_threshold=0.6, min_gap=3,
                      dp_sigma=sigma, detect_on_dp=(sigma > 0), seed=seed)
    detected = [t for t in range(n_windows) if s.update(emb[row_idx[t * W:(t + 1) * W]]).is_drift]
    return evaluate_drift_detection(detected, true_cps, tol=2).f1


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m7a
    seeds = list(c.get("seeds", [0, 1, 2]))
    rr_trials = c.get("rr_trials", 20)
    epsilons = list(c.epsilons)
    cache = FeatureCache.load(f"{cfg.paths.cache}/{c.dataset}/{cfg.backbone.name}")
    emb = cache.embeddings.to(device).float()

    rows = []
    for eps in epsilons:
        eps = float("inf") if eps == 0 else float(eps)   # 0 sentinel => no DP (clean)
        p = rr_truth_prob(eps)
        bit_f1s, cont_f1s = [], []
        sigma = float("inf") if eps == 0 else (math.sqrt(2 * math.log(1.25 / DELTA)) / eps)
        for seed in seeds:
            set_seed(seed)
            bits, true_cps, _, n_windows, _ = _clean_bits(cache, emb, seed)
            # event-bit randomized response, averaged over RR draws
            for tr in range(rr_trials):
                gen = torch.Generator().manual_seed(1000 * seed + tr)
                noisy = randomized_response(bits, eps, generator=gen)
                detected = torch.nonzero(noisy == 1, as_tuple=True)[0].tolist()
                bit_f1s.append(evaluate_drift_detection(detected, true_cps, tol=2).f1)
            cont_f1s.append(_continuous_f1(cache, emb, seed, sigma if math.isfinite(sigma) else 0.0))
        rows.append({
            "epsilon": (None if math.isinf(eps) else eps),
            "rr_truth_prob": p,
            "continuous_sigma": (None if math.isinf(sigma) else round(sigma, 3)),
            "eventbit_f1_mean": float(np.mean(bit_f1s)), "eventbit_f1_std": float(np.std(bit_f1s)),
            "continuous_f1_mean": float(np.mean(cont_f1s)), "continuous_f1_std": float(np.std(cont_f1s)),
        })
        log.info("  eps=%s p=%.3f | event-bit F1=%.3f+/-%.3f | continuous F1=%.3f",
                 rows[-1]["epsilon"], p, rows[-1]["eventbit_f1_mean"], rows[-1]["eventbit_f1_std"],
                 rows[-1]["continuous_f1_mean"])

    result = {
        "run_id": run_id, "module": "M1_drift_sentinel", "phase": 7.5,
        "dataset": c.dataset, "seeds": seeds, "rr_trials": rr_trials, "delta": DELTA,
        "sweep": rows,
        "notes": "event bit = thresholded is_drift released via eps-LDP randomized response (sensitivity 1 bit); continuous = 7A Gaussian on d (sigma matched to same eps via Delta=1). Both drift-F1 on the same synthetic CORe50 stream.",
    }
    rp = RunPaths(module="M1_drift_sentinel", run_id=run_id).make()
    rp.write_metrics(result)
    print(json.dumps(result, indent=2))
    return result
