"""Phase 9: unified class-IL harness for baselines + ablations (CORe50).

Every method runs through the SAME class-incremental single-pass loop on the SAME
frozen features at a MATCHED memory budget; only the replay-memory strategy (and an
optional A-GEM-style gradient correction) differs. This is a fair, same-harness
comparison. The external methods are faithful REIMPLEMENTATIONS of the published
core mechanism (not the authors' code) -- stated explicitly in the report.

Methods:
  naive            - no memory (forgetting floor)
  er               - Experience Replay (reservoir, real samples)
  fcl_online       - FCL-Online [7] core: uncertainty-prioritized replay (reimpl)
  fedagc           - FedAGC [9] core: centroid memory + A-GEM gradient correction (reimpl)
  sentinel         - SENTINEL M1+M3: drift-gated compressed prototypes + replay (ours)
Ablations (via flags): sentinel_noreplay (= naive), sentinel_nodriftgate (grow always).
"""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from sentinel.data.stream import FeatureCache, class_incremental_split
from sentinel.eval.continual import PrequentialAccuracy, compute_cl_metrics
from sentinel.experiments.memory_strategies import (
    CentroidMemory, NoMemory, PrototypeMemoryStrategy, ReservoirER, UncertaintyBuffer,
)
from sentinel.modules.m1_drift_sentinel import DriftSentinel, mean_softmax_entropy
from sentinel.modules.m2_online_learner import OnlineLearner, predict
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger


def _make_strategy(name, feat_dim, budget, device, seed):
    if name in ("naive", "sentinel_noreplay"):
        return NoMemory()
    if name == "er":
        return ReservoirER(feat_dim, budget=budget, device=device, seed=seed)
    if name == "fcl_online":
        return UncertaintyBuffer(feat_dim, budget=budget, device=device, seed=seed)
    if name == "fedagc":
        return CentroidMemory(feat_dim, per_class=max(1, budget // 10), device=device, seed=seed)
    if name == "sentinel":
        return PrototypeMemoryStrategy(feat_dim, budget=budget, per_concept=max(1, budget // 10),
                                       device=device, seed=seed, drift_gate=True)
    if name == "sentinel_nodriftgate":
        return PrototypeMemoryStrategy(feat_dim, budget=budget, per_concept=max(1, budget // 10),
                                       device=device, seed=seed, drift_gate=False)
    raise ValueError(f"unknown method {name}")


def _agem_project(model, opt, x, y, mem_batch):
    """A-GEM-style asymmetric correction (FedAGC core): project the current gradient so
    it does not increase loss on the memory batch."""
    opt.zero_grad(set_to_none=True)
    F.cross_entropy(model(x), y).backward()
    g = torch.cat([p.grad.reshape(-1) for p in model.parameters() if p.grad is not None])
    opt.zero_grad(set_to_none=True)
    rx, ry = mem_batch
    F.cross_entropy(model(rx), ry).backward()
    gref = torch.cat([p.grad.reshape(-1) for p in model.parameters() if p.grad is not None])
    dot = torch.dot(g, gref)
    if dot < 0:
        g = g - (dot / (gref.dot(gref) + 1e-12)) * gref
    # write projected gradient back
    opt.zero_grad(set_to_none=True)
    off = 0
    for p in model.parameters():
        n = p.numel()
        p.grad = g[off:off + n].view_as(p).clone()
        off += n
    opt.step()


def _run_method(method, cache, emb, labels_all, classes, train_blocks, test_blocks,
                device, cfg, seed):
    feat_dim = cache.feat_dim
    T = len(classes)
    budget = cfg.get("budget", 20)
    strat = _make_strategy(method, feat_dim, budget, device, seed)
    use_replay = method != "naive" and method != "sentinel_noreplay"
    use_agem = method == "fedagc"
    model = OnlineLearner(feat_dim, T, use_adapter=cfg.get("use_adapter", True)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.get("adapter_lr", 5e-4),
                          momentum=cfg.get("momentum", 0.9))
    sentinel = DriftSentinel(ref_mode="previous", warmup=10, min_threshold=0.6, min_gap=3, seed=seed)
    bs, steps = cfg.get("batch_size", 32), cfg.get("sgd_steps", 2)
    preq = PrequentialAccuracy()
    R = [[0.0] * T for _ in range(T)]

    for i in range(T):
        rows = train_blocks[i]
        for s in range(0, len(rows), bs):
            sel = rows[s:s + bs]
            x, y = emb[sel], labels_all[sel]
            with torch.no_grad():
                logits = model(x)
                unc = -(torch.softmax(logits, 1) * torch.log_softmax(logits, 1)).sum(1)
            is_drift = sentinel.update(x).is_drift
            preq.update(int((predict(model, x) == y).sum()), len(sel))
            strat.add(x, y, uncertainty=unc, is_drift=is_drift)
            replay = strat.replay(bs) if use_replay else None
            if use_agem and replay is not None:
                _agem_project(model, opt, x, y, replay)
            else:
                for _ in range(steps):
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(x), y)
                    if replay is not None:
                        rx, ry = replay
                        loss = loss + F.cross_entropy(model(rx), ry)
                    loss.backward(); opt.step()
        for j in range(T):
            rows_te = test_blocks[j]
            model.eval()
            with torch.no_grad():
                R[i][j] = float((model(emb[rows_te]).argmax(1) == labels_all[rows_te]).float().mean())
    m = compute_cl_metrics(R)
    return {"method": method, "avg_accuracy": m.avg_accuracy, "bwt": m.bwt,
            "forgetting": m.forgetting, "online_acc": preq.value,
            "memory_vectors": strat.n_vectors(),
            "memory_floats": strat.n_vectors() * feat_dim}


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m9b
    cache = FeatureCache.load(f"{cfg.paths.cache}/{c.dataset}/{cfg.backbone.name}")
    emb = cache.embeddings.to(device).float()
    labels_all = cache.labels("category").to(device).long()
    classes, train_blocks, test_blocks = class_incremental_split(cache, "category", test_frac=0.2)

    methods = list(c.get("methods",
                   ["naive", "er", "fcl_online", "fedagc", "sentinel",
                    "sentinel_noreplay", "sentinel_nodriftgate"]))
    seeds = list(c.get("seeds", [0, 1, 2]))
    agg = {}
    for method in methods:
        runs = []
        for seed in seeds:
            set_seed(seed)
            runs.append(_run_method(method, cache, emb, labels_all, classes,
                                    train_blocks, test_blocks, device, c, seed))
        def mean(k): return sum(r[k] for r in runs) / len(runs)
        agg[method] = {k: mean(k) for k in ("avg_accuracy", "bwt", "forgetting", "online_acc")}
        agg[method]["memory_vectors"] = runs[0]["memory_vectors"]
        agg[method]["memory_floats"] = runs[0]["memory_floats"]
        log.info("  %-20s avg_acc=%.3f forget=%.3f mem_vecs=%d",
                 method, agg[method]["avg_accuracy"], agg[method]["forgetting"], agg[method]["memory_vectors"])

    result = {"run_id": run_id, "module": "eval", "phase": 9, "dataset": c.dataset,
              "budget": c.get("budget", 20), "seeds": seeds, "results": agg,
              "notes": "class-IL single-pass on CORe50 cached features; matched memory budget; external methods are faithful reimplementations of the published core mechanism (FCL-Online [7] uncertainty replay; FedAGC [9] centroid memory + A-GEM correction), NOT the authors' code."}
    rp = RunPaths(module="eval", run_id=run_id).make()
    rp.write_metrics(result)
    print(json.dumps(result, indent=2))
    return result
