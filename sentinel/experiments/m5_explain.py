"""Phase 8 runner: M5 explainability on the Avenue anomaly runs + federated attribution.

Produces operator-facing explanations and saves example figures to
results/M5_explainability/<run_id>/:
  1. Temporal drift/anomaly heatmap: per-frame anomaly score vs ground truth (one video).
  2. Captum saliency: pixel attribution of the anomaly score for anomalous frames, with
     a quantitative "saliency-in-mask" pointing metric (fraction of saliency inside GT).
  3. Adaptation attribution: which client moved the global model during federated aggregation.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig
from scipy.io import loadmat

from sentinel.backbone.factory import build_backbone, build_transform, default_image_size
from sentinel.modules.m5_explainability import (
    SoftMinAnomalyScorer, adaptation_attribution, drift_score_series,
    saliency_in_mask_fraction, saliency_map,
)
from sentinel.modules.m6_anomaly_head import ContinualAnomalyHead
from sentinel.utils import get_device, set_seed
from sentinel.utils.logging import RunPaths, get_logger


def _avenue_paths(data_root):
    root = Path(data_root) / "avenue"
    tv = [p for p in root.rglob("testing_videos") if list(p.glob("*.avi"))][0]
    ld = [p for p in root.rglob("testing_label_mask") if p.is_dir()][0]
    return tv, ld


def _load_masks(label_dir, vid):
    for cand in (f"{vid}_label.mat", f"{vid:02d}_label.mat"):
        mp = Path(label_dir) / cand
        if mp.exists():
            v = loadmat(str(mp))["volLabel"]
            return [np.asarray(v[0, t]) for t in range(v.shape[1])]
    return None


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m5
    cache_dir = Path(cfg.paths.cache) / "avenue" / cfg.backbone.name
    tr = torch.load(cache_dir / "train_emb.pt", map_location="cpu")
    te = torch.load(cache_dir / "test_emb.pt", map_location="cpu")
    tel = torch.load(cache_dir / "test_labels.pt", map_location="cpu")
    tem = torch.load(cache_dir / "test_meta.pt", map_location="cpu")

    rp = RunPaths(module="M5_explainability", run_id=run_id).make()
    set_seed(0)

    # normalized appearance bank (a coreset of normal features)
    def norm(x): return x / (x.norm(dim=1, keepdim=True) + 1e-8)
    idx = torch.randperm(tr.shape[0])[: c.get("bank", 2000)]
    bank = norm(tr[idx]).to(device)

    # ---- 1. temporal DRIFT heatmap: the M1 drift score d(t) -- the loop's control signal ----
    # (FIX5) This panel is driven by the M1 drift SCORE d(t), not the M6 anomaly-score trace.
    vids = tem["video"]
    counts = {int(v): int(tel[vids == v].sum()) for v in vids.unique()}
    demo_vid = max(counts, key=counts.get)
    vmask = vids == demo_vid
    te_v = norm(te[vmask]).to(device)
    gt = tel[vmask].numpy()
    # M1 drift score over the time-ordered stream (two-window RBF-MMD) -- the loop control signal
    d_series, thr_series, fires = drift_score_series(te_v, window=c.get("drift_window", 16), seed=0)
    # M6 anomaly score kept only as a faint reference (a DIFFERENT signal, for context/export)
    head = ContinualAnomalyHead(te.shape[1], memory_size=c.get("bank", 2000), k=5, device=device, seed=0)
    head.fit_offline(norm(tr).to(device))
    anom = head.score(te_v).numpy()

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.fill_between(range(len(gt)), 0, gt, color="#d62728", alpha=0.18, step="mid", label="GT anomaly")
    ax.plot(d_series, color="#2a78d6", lw=1.8, label="M1 drift score d(t)")
    ax.plot(thr_series, color="#52514e", lw=1.0, ls="--", label="adaptive threshold")
    if fires:
        ax.plot(fires, d_series[fires], "v", color="#e34948", ms=8, ls="none", label="drift event")
    ax.set_ylim(0, 1.0)
    ax.set_title(f"Avenue test video {demo_vid}: M1 drift score d(t) (loop control signal) vs GT anomaly")
    ax.set_xlabel("frame"); ax.set_ylabel("drift score d"); ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(rp.results / f"drift_heatmap_v{demo_vid}.png", dpi=110); plt.close(fig)

    # export the REAL drift series so scripts/make_figures.py can render the paper figure
    figdir = Path("results/FIGURES"); figdir.mkdir(parents=True, exist_ok=True)
    np.savez(figdir / "drift_series.npz", video=int(demo_vid), d=d_series, thr=thr_series,
             fires=np.array(fires, dtype=int), gt=gt, anomaly=anom)

    # ---- 2. Captum saliency on a few anomalous frames + pointing metric ----
    test_videos_dir, label_dir = _avenue_paths(cfg.paths.datasets)
    backbone, _ = build_backbone(cfg.backbone.name, frozen=True)
    backbone = backbone.to(device).eval()
    scorer = SoftMinAnomalyScorer(backbone, bank, temperature=c.get("temperature", 0.5)).to(device).eval()
    transform = build_transform(default_image_size(cfg.backbone.name))

    masks = _load_masks(label_dir, demo_vid)
    cap = cv2.VideoCapture(str(Path(test_videos_dir) / f"{demo_vid:02d}.avi"))
    frames_bgr = []
    ok = True
    while ok:
        ok, b = cap.read()
        if ok:
            frames_bgr.append(b)
    cap.release()

    anom_frames = [t for t in range(min(len(frames_bgr), len(gt))) if gt[t] == 1]
    picks = anom_frames[:: max(1, len(anom_frames) // c.get("n_saliency", 3))][: c.get("n_saliency", 3)]
    in_mask_fracs = []
    for t in picks:
        rgb = cv2.cvtColor(frames_bgr[t], cv2.COLOR_BGR2RGB)
        from PIL import Image
        x = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
        sal = saliency_map(scorer, x, method="ig", steps=c.get("ig_steps", 24))  # (H,W) in model res
        H0, W0 = rgb.shape[:2]
        sal_full = cv2.resize(sal.numpy(), (W0, H0))
        if masks is not None and t < len(masks):
            m = (np.asarray(masks[t]) != 0).astype(float)
            m = cv2.resize(m, (W0, H0))
            in_mask_fracs.append(saliency_in_mask_fraction(torch.tensor(sal_full), torch.tensor(m)))
        fig, axs = plt.subplots(1, 2, figsize=(9, 3))
        axs[0].imshow(rgb); axs[0].set_title(f"frame {t} (anomalous)"); axs[0].axis("off")
        axs[1].imshow(rgb); axs[1].imshow(sal_full, cmap="jet", alpha=0.5)
        axs[1].set_title("anomaly saliency (Captum IG)"); axs[1].axis("off")
        fig.tight_layout(); fig.savefig(rp.results / f"saliency_v{demo_vid}_f{t}.png", dpi=110); plt.close(fig)

    pointing = float(np.mean(in_mask_fracs)) if in_mask_fracs else float("nan")

    # ---- 3. adaptation attribution (which client moved the global model) ----
    attrib = _adaptation_attribution_demo(cfg, device)

    result = {
        "run_id": run_id, "module": "M5_explainability", "phase": 8, "dataset": "avenue",
        "demo_video": demo_vid, "n_saliency_frames": len(picks),
        "saliency_in_mask_fraction_mean": pointing,
        "random_baseline_in_mask": float(np.mean([ (np.asarray(masks[t])!=0).mean() for t in picks ])) if masks else None,
        "adaptation_attribution_top": attrib[:3],
        "figures": [p.name for p in sorted(rp.results.glob("*.png"))],
        "notes": "saliency-in-mask = fraction of Captum IG attribution mass inside the GT anomaly mask; compare to random_baseline_in_mask (mask area fraction). Adaptation attribution ranks clients by projection of their update onto the global update.",
    }
    rp.write_metrics(result)
    log.info("M5: %d figures saved -> %s | saliency-in-mask=%.3f (random %.3f) | top client=%s",
             len(result["figures"]), rp.results, pointing,
             result["random_baseline_in_mask"] or float("nan"), attrib[0]["cid"] if attrib else None)
    print(json.dumps(result, indent=2))
    return result


def _adaptation_attribution_demo(cfg, device):
    """One CORe50 federated round; attribute the global update to clients."""
    from sentinel.data.stream import FeatureCache
    from sentinel.experiments.m4_sync import TEST_SESSIONS, _rows_for_sessions
    from sentinel.federation import FederatedClient, FedAvgServer, get_parameters, set_parameters, aggregate
    cache = FeatureCache.load(f"{cfg.paths.cache}/core50/{cfg.backbone.name}")
    emb = cache.embeddings.to(device).float()
    labels = cache.labels("category").to(device).long()
    n_classes = int(labels.max()) + 1
    train_sessions = [s for s in sorted(set(cache.session.tolist())) if s not in TEST_SESSIONS]
    clients = [FederatedClient(k, cache.feat_dim, n_classes,
                               _rows_for_sessions(cache, [train_sessions[k]], device),
                               emb, labels, device, local_epochs=1, batch_size=64, seed=0)
               for k in range(len(train_sessions))]
    server = FedAvgServer(cache.feat_dim, n_classes, device)
    before = get_parameters(server.global_model)
    results = [(c.fit(before)) for c in clients]
    client_params = [r[0] for r in results]
    weights = [float(r[1]) for r in results]
    set_parameters(server.global_model, aggregate([(p, w) for p, w in zip(client_params, weights)]))
    after = get_parameters(server.global_model)
    return adaptation_attribution(client_params, before, after, weights)
