"""Optional: OVERLAPPING-camera surveillance federation — does aggregation improve ACCURACY
(not just efficiency) when cameras SHARE a concept but each has scarce local data?

Contrast with the disjoint-scene keystone (m9_fedanomaly) where local == fedavg == fed_sentinel.
Here we manufacture genuine concept overlap + local scarcity:
  - take n_scenes ShanghaiTech scene(s); split EACH scene's NORMAL train frames across
    n_cameras virtual cameras (disjoint slices) -> all cameras of a scene share that concept
    but each sees only ~1/n_cameras of it;
  - sweep a per-camera data FRACTION f (each camera keeps f of its slice) to vary scarcity.

Compare (identical ResNet-18 features, unsupervised, frame-level AUC on each scene's test):
  centralized  (pool all cameras' normals; upper bound)
  fed_sentinel (drift-aware CLUSTERED aggregation; collapses to fedavg for a single concept)
  fedavg_proto (plain union of camera prototypes)
  local_only   (each camera scores with its OWN prototypes; mean per-camera AUC)
  er_local     (ER reference: raw reservoir per camera)

Claim under test: with shared concepts + scarce local data, fedavg/fed_sentinel BEAT local_only
(unlike the disjoint keystone). HONEST: if not, report the null result.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig

from sentinel.experiments.m9_fedanomaly import _auc_ap, _kmeans_protos, _knn_scores, _norm, _scene_map
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger


def _ci95(vals):
    v = [x for x in vals if not np.isnan(x)]
    n = len(v)
    if n == 0:
        return float("nan"), 0.0
    m = sum(v) / n
    if n < 2:
        return m, 0.0
    sd = (sum((x - m) ** 2 for x in v) / (n - 1)) ** 0.5
    return m, 1.96 * sd / (n ** 0.5)


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m9o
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

    # choose scene(s): most test-anomalous frames (AUC well-defined) with substantial train data
    cand = []
    for s in sorted(set(tr_scene) & set(te_scene)):
        n_anom = int(tel[te_scene == s].sum()); n_tr = int((tr_scene == s).sum())
        if n_anom > 0 and n_tr > 2000:
            cand.append((n_anom, n_tr, s))
    cand.sort(reverse=True)
    scenes = ([c.get("scene")] if c.get("scene", "auto") != "auto"
              else [t[2] for t in cand[: c.get("n_scenes", 1)]])
    N = c.get("n_cameras", 6)
    P, k = c.get("protos_per_client", 32), c.get("k", 5)
    fractions = list(c.get("fractions", [0.1, 0.25, 0.5, 1.0]))
    seeds = list(c.get("seeds", [0, 1, 2]))
    log.info("overlap experiment: scenes=%s, %d cameras/scene, fractions=%s", scenes, N, fractions)

    configs = ["centralized", "fed_sentinel", "fedavg_proto", "local_only", "er_local"]
    table = {cfgname: {} for cfgname in configs}

    for f in fractions:
        per_seed = {cfgname: [] for cfgname in configs}
        for seed in seeds:
            set_seed(seed)
            g = torch.Generator(device=device).manual_seed(seed)
            # build camera slices per scene, then banks
            central_pool, fedavg_bank = [], []
            local_scores, local_labels = [], []      # per (scene,camera): AUC of local bank
            er_scores = []
            scene_test = {}
            for s in scenes:
                s_tr = torch.nonzero(torch.tensor(tr_scene == s, device=device), as_tuple=True)[0]
                s_te = torch.nonzero(torch.tensor(te_scene == s, device=device), as_tuple=True)[0]
                scene_test[s] = (te[s_te], tel[te_scene == s])
                s_tr = s_tr[torch.randperm(len(s_tr), generator=g, device=device)]
                slices = torch.chunk(s_tr, N)
                for sl in slices:
                    take = max(1, int(len(sl) * f))
                    rows = sl[:take]
                    feats = tr[rows]
                    central_pool.append(feats)
                    proto = _kmeans_protos(feats, P, seed)
                    fedavg_bank.append(proto)
                    # local-only AUC for this camera (scored on its scene's test)
                    xt, lab = scene_test[s]
                    local_scores.append((_knn_scores(xt, proto, k), lab))
                    er_idx = torch.randperm(len(feats), generator=g, device=device)[:P]
                    er_scores.append((_knn_scores(xt, feats[er_idx], k), lab))
            central_bank = torch.cat(central_pool, 0)
            fed_bank = torch.cat(fedavg_bank, 0)      # single concept -> fed_sentinel == fedavg union

            # aggregate AUC (pool all scenes' test frames) for shared-bank configs
            def agg_auc(bank):
                sc, lb = [], []
                for s in scenes:
                    xt, lab = scene_test[s]
                    sc.append(_knn_scores(xt, bank, k)); lb.append(lab)
                return _auc_ap(np.concatenate(sc), np.concatenate(lb))[0]

            per_seed["centralized"].append(agg_auc(central_bank))
            per_seed["fedavg_proto"].append(agg_auc(fed_bank))
            per_seed["fed_sentinel"].append(agg_auc(fed_bank))  # 1 concept => same union
            per_seed["local_only"].append(float(np.mean([_auc_ap(s_, l_)[0] for s_, l_ in local_scores])))
            per_seed["er_local"].append(float(np.mean([_auc_ap(s_, l_)[0] for s_, l_ in er_scores])))

        for cfgname in configs:
            m, ci = _ci95(per_seed[cfgname])
            table[cfgname][str(f)] = {"auc_mean": m, "auc_ci95": ci,
                                      "auc_seeds": [float(v) for v in per_seed[cfgname]]}  # paired sig.
        log.info("  f=%.2f | central=%.3f fed_sentinel=%.3f fedavg=%.3f local=%.3f er_local=%.3f",
                 f, table["centralized"][str(f)]["auc_mean"], table["fed_sentinel"][str(f)]["auc_mean"],
                 table["fedavg_proto"][str(f)]["auc_mean"], table["local_only"][str(f)]["auc_mean"],
                 table["er_local"][str(f)]["auc_mean"])

    # headline: gap of aggregation over local-only at each fraction
    gaps = {str(f): table["fedavg_proto"][str(f)]["auc_mean"] - table["local_only"][str(f)]["auc_mean"]
            for f in fractions}
    result = {
        "run_id": run_id, "module": "M4_aggregation", "phase": 8, "dataset": "shanghaitech",
        "setting": "OVERLAPPING-camera surveillance federation (shared concept + local scarcity)",
        "scenes": scenes, "n_cameras": N, "protos_per_client": P, "k": k,
        "fractions": fractions, "seeds": seeds, "results": table,
        "fedavg_minus_local_by_fraction": gaps,
        "aggregation_helps": bool(any(v > 0.01 for v in gaps.values())),
        "notes": "identical ResNet-18 features; unsupervised frame-level AUC. fed_sentinel==fedavg for a single shared concept (clustering collapses to one group with kNN scoring). Tests whether pooling beats local-only under overlap+scarcity; null result reported plainly if not.",
    }
    rp = RunPaths(module="M4_aggregation", run_id=run_id).make()
    rp.write_metrics(result)
    log.info("OVERLAP: fedavg-minus-local by fraction: %s | aggregation_helps=%s",
             {k: round(v, 3) for k, v in gaps.items()}, result["aggregation_helps"])
    print(json.dumps(result, indent=2))
    return result
