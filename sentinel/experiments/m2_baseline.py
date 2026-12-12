"""Phase 2 runner: naive online fine-tuning baseline for M2 (one camera, no federation).

Class-incremental single-pass stream over cached CORe50 features. Update fires on
every batch (no drift gate, no replay) -> this is the accuracy/forgetting FLOOR that
later modules (M1 gate, M3 replay, M4 aggregation) must improve on.

Measured: prequential (test-then-train) online accuracy, plus the T x T accuracy
matrix R from which ACC / BWT / Forgetting are computed (Section 9).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from omegaconf import DictConfig

from sentinel.data.stream import FeatureCache, class_incremental_split
from sentinel.eval.continual import PrequentialAccuracy, compute_cl_metrics
from sentinel.modules.m2_online_learner import OnlineLearner, online_update, predict
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger


@torch.no_grad()
def _eval_rows(model, emb, labels, rows, batch=4096) -> float:
    if len(rows) == 0:
        return float("nan")
    model.eval()
    correct = 0
    for s in range(0, len(rows), batch):
        sel = rows[s : s + batch]
        correct += int((model(emb[sel]).argmax(1) == labels[sel]).sum())
    return correct / len(rows)


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    m2 = cfg.m2
    set_seed(cfg.get("seed", 0))

    cache_dir = Path(cfg.paths.cache) / m2.dataset / cfg.backbone.name
    log.info("Loading feature cache: %s", cache_dir)
    cache = FeatureCache.load(cache_dir)

    label_key = m2.get("label_key", "category")
    emb = cache.embeddings.to(device).float()
    labels = cache.labels(label_key).to(device).long()

    classes, train_blocks, test_blocks = class_incremental_split(
        cache, label_key=label_key, test_frac=m2.get("test_frac", 0.2)
    )
    T = len(classes)
    n_train = sum(len(b) for b in train_blocks)
    n_test = sum(len(b) for b in test_blocks)
    log.info("Class-IL: %d classes, %d train / %d test frames", T, n_train, n_test)

    model = OnlineLearner(
        feat_dim=cache.feat_dim,
        n_classes=T,
        use_adapter=m2.get("use_adapter", True),
        hidden=m2.get("hidden", 256),
    ).to(device)
    opt = torch.optim.SGD(
        model.parameters(), lr=m2.get("adapter_lr", 5e-4), momentum=m2.get("momentum", 0.9)
    )

    preq = PrequentialAccuracy()
    R = [[0.0] * T for _ in range(T)]
    bs = m2.get("batch_size", 32)
    steps = m2.get("sgd_steps", 2)

    for i, c in enumerate(classes):
        rows = train_blocks[i]
        for start in range(0, len(rows), bs):
            sel = rows[start : start + bs]
            x, y = emb[sel], labels[sel]
            # test-then-train (prequential): predict BEFORE updating on this batch
            pred = predict(model, x)
            preq.update(int((pred == y).sum()), len(sel))
            online_update(model, opt, x, y, steps=steps)
        # after finishing experience i, evaluate on every class's held-out test
        for j in range(T):
            R[i][j] = _eval_rows(model, emb, labels, test_blocks[j])
        log.info("after exp %d (class %s): seen-acc=%.3f", i, c, sum(R[i][: i + 1]) / (i + 1))

    metrics = compute_cl_metrics(R)
    result = {
        "run_id": run_id,
        "module": "M2_online_learner",
        "phase": 2,
        "dataset": m2.dataset,
        "backbone": cache.backbone,
        "label_key": label_key,
        "n_classes": T,
        "n_train": n_train,
        "n_test": n_test,
        "use_adapter": bool(m2.get("use_adapter", True)),
        "adapter_lr": m2.get("adapter_lr", 5e-4),
        "sgd_steps": steps,
        "batch_size": bs,
        "prequential_online_acc": preq.value,
        "avg_accuracy": metrics.avg_accuracy,
        "bwt": metrics.bwt,
        "forgetting": metrics.forgetting,
        "final_per_experience": metrics.final_per_experience,
        "acc_matrix": R,
    }

    rp = RunPaths(module="M2_online_learner", run_id=run_id).make()
    rp.write_metrics(result)
    torch.save({"model": model.state_dict(), "classes": classes}, rp.checkpoints / "model.pt")
    log.info(
        "M2 baseline: online_acc=%.3f avg_acc=%.3f BWT=%.3f forgetting=%.3f",
        preq.value, metrics.avg_accuracy, metrics.bwt, metrics.forgetting,
    )
    if wandb_run is not None:
        wandb_run.log({k: result[k] for k in
                       ("prequential_online_acc", "avg_accuracy", "bwt", "forgetting")})
    print(json.dumps({k: v for k, v in result.items() if k != "acc_matrix"}, indent=2))
    return result
