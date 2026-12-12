"""Phase 9 (sprint) unified baseline field: naive, EWC, LwF, ER, FCL-Online, FedAGC, SENTINEL.

Same class-IL harness + frozen features + matched budget for ALL methods (fair). External
methods are faithful reimplementations of the published core mechanism (see cl_methods.py),
NOT the authors' code. Reports mean +/- 95% CI over seeds at budgets {20, 200}.
"""
from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from sentinel.data.stream import FeatureCache, class_incremental_split
from sentinel.eval.continual import PrequentialAccuracy, compute_cl_metrics
from sentinel.experiments import cl_methods as M
from sentinel.modules.m1_drift_sentinel import DriftSentinel
from sentinel.modules.m2_online_learner import OnlineLearner, predict
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger


def _make_method(name, model, feat_dim, budget, device, seed, c):
    per = max(1, budget // 10)
    if name == "naive": return M.Naive()
    if name == "er": return M.ER(feat_dim, budget, device, seed)
    if name == "fcl_online": return M.FCLOnline(feat_dim, budget, device, seed)
    if name == "fedagc": return M.FedAGC(feat_dim, budget, device, seed, per_class=per,
                                         asym_floor=c.get("fedagc_asym_floor", 0.5),
                                         rehearsal_bs=c.get("fedagc_rehearsal_bs", None))
    if name == "ewc": return M.EWC(model, c.get("ewc_lambda", 1000.0), device,
                                  fisher_samples=c.get("ewc_fisher_samples", 512),
                                  fisher_batch_size=c.get("ewc_fisher_batch_size", 32),
                                  seed=seed, decay=c.get("ewc_fisher_decay", 1.0))
    if name == "lwf": return M.LwF(c.get("lwf_alpha", 1.0), c.get("lwf_T", 2.0), device)
    if name == "sentinel": return M.Sentinel(feat_dim, budget, per, device, seed, drift_gate=True)
    if name == "sentinel_nogate": return M.Sentinel(feat_dim, budget, per, device, seed, drift_gate=False)
    raise ValueError(name)


def _run(name, cache, emb, labels, classes, train_blocks, test_blocks, device, c, seed, budget):
    set_seed(seed)
    T = len(classes); fd = cache.feat_dim
    model = OnlineLearner(fd, T, use_adapter=c.get("use_adapter", True)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=c.get("adapter_lr", 5e-4), momentum=c.get("momentum", 0.9))
    method = _make_method(name, model, fd, budget, device, seed, c)
    sentinel = DriftSentinel(ref_mode="previous", warmup=10, min_threshold=0.6, min_gap=3, seed=seed)
    bs, steps = c.get("batch_size", 32), c.get("sgd_steps", 2)
    preq = PrequentialAccuracy(); R = [[0.0] * T for _ in range(T)]

    for i in range(T):
        rows = train_blocks[i]
        for s in range(0, len(rows), bs):
            sel = rows[s:s + bs]; x, y = emb[sel], labels[sel]
            with torch.no_grad():
                lg = model(x); unc = -(torch.softmax(lg, 1) * torch.log_softmax(lg, 1)).sum(1)
            is_drift = sentinel.update(x).is_drift
            preq.update(int((predict(model, x) == y).sum()), len(sel))
            method.observe_batch(model, x, y, unc, is_drift)
            replay = method.replay(bs)
            if method.custom_update is not None:
                method.custom_update(model, opt, x, y, replay)
            else:
                for _ in range(steps):
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(x), y)
                    if replay is not None:
                        rx, ry = replay; loss = loss + F.cross_entropy(model(rx), ry)
                    loss = loss + method.extra_loss(model, x, y)
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError(f"non-finite {name} loss in experience {i}")
                    loss.backward(); opt.step()
        method.on_experience_end(model, rows, emb, labels)
        model.eval()
        with torch.no_grad():
            for j in range(T):
                r = test_blocks[j]
                R[i][j] = float((model(emb[r]).argmax(1) == labels[r]).float().mean())
    m = compute_cl_metrics(R)
    result = {"avg_accuracy": m.avg_accuracy, "forgetting": m.forgetting, "bwt": m.bwt,
              "online_acc": preq.value, "memory_vectors": method.n_vectors(),
              "acc_matrix": R,
              "model_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters())}
    if name == "ewc":
        result["fisher_diagnostics"] = method.fisher_diagnostics
        result["fisher_and_reference_bytes"] = sum(p.numel() * p.element_size() for p in [*method.fisher, *method.star])
    return result


def _ci95(vals):
    n = len(vals); mean = sum(vals) / n
    if n < 2: return mean, 0.0
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    return mean, 1.96 * math.sqrt(var) / math.sqrt(n)


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.m9b2
    cache = FeatureCache.load(f"{cfg.paths.cache}/{c.dataset}/{cfg.backbone.name}")
    emb = cache.embeddings.to(device).float()
    labels = cache.labels("category").to(device).long()
    classes, train_blocks, test_blocks = class_incremental_split(cache, "category", test_frac=0.2)
    methods = list(c.get("methods", ["naive", "ewc", "lwf", "er", "fcl_online", "fedagc", "sentinel"]))
    seeds = list(c.get("seeds", [0, 1, 2, 3, 4]))
    budgets = list(c.get("budgets", [20, 200]))

    out = {}
    for budget in budgets:
        out[str(budget)] = {}
        for name in methods:
            runs = [_run(name, cache, emb, labels, classes, train_blocks, test_blocks, device, c, s, budget)
                    for s in seeds]
            acc_seeds = [r["avg_accuracy"] for r in runs]
            fgt_seeds = [r["forgetting"] for r in runs]
            acc_m, acc_ci = _ci95(acc_seeds)
            fgt_m, fgt_ci = _ci95(fgt_seeds)
            out[str(budget)][name] = {
                "avg_acc_mean": acc_m, "avg_acc_ci95": acc_ci,
                "forgetting_mean": fgt_m, "forgetting_ci95": fgt_ci,
                "avg_acc_seeds": acc_seeds, "forgetting_seeds": fgt_seeds,  # per-seed (paired sig. tests)
                "memory_vectors": runs[0]["memory_vectors"], "n_seeds": len(seeds)}
            log.info("  b=%d %-16s avg_acc=%.3f+/-%.3f forget=%.3f mem=%d",
                     budget, name, acc_m, acc_ci, fgt_m, out[str(budget)][name]["memory_vectors"])

    result = {"run_id": run_id, "module": "eval", "phase": 9, "dataset": c.dataset,
              "budgets": budgets, "seeds": seeds, "methods": methods,
              "ewc_lambda": c.get("ewc_lambda", 1000.0), "lwf_alpha": c.get("lwf_alpha", 1.0),
              "lwf_T": c.get("lwf_T", 2.0), "results": out,
              "notes": "class-IL CORe50 frozen features; identical harness/budget/seeds for all methods; EWC/LwF standard, FCL-Online(step-sort)+FedAGC(task-boundary CBRSS+ACGU) are faithful reimplementations (not authors' code)."}
    rp = RunPaths(module="eval", run_id=run_id).make()
    rp.write_metrics(result)
    print(json.dumps(result, indent=2))
    return result
