"""Phase 4 runner: close the SENTINEL loop (M1 -> M2/M3) and measure forgetting.

Same class-incremental CORe50 protocol as the Phase-2 baseline, now with:
  - M1 DriftSentinel scoring each batch -> drift flag d,
  - M3 PrototypeMemory whose growth is GATED by drift (grow-on-novelty) + merging,
  - M3 prototype replay mixed into every M2 update to resist temporal forgetting,
  - (optional) event-triggered M2 that only learns in drift-triggered bursts.

Compare avg_acc / forgetting against the Phase-2 floor (avg_acc 0.114, forgetting 0.985).
Ablation flag `use_replay=false` should reproduce the floor.
"""
from __future__ import annotations

import json
import hashlib
import math
import sys
import time
from collections import deque

import torch
from omegaconf import DictConfig

from sentinel.data.stream import FeatureCache, class_incremental_split
from sentinel.eval.continual import PrequentialAccuracy, compute_cl_metrics
from sentinel.modules.m1_drift_sentinel import DriftSentinel
from sentinel.modules.m2_online_learner import OnlineLearner, online_update, predict
from sentinel.modules.m3_prototype_memory import PrototypeMemory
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


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None,
        forced_update_schedule: list[bool] | None = None) -> dict:
    log = get_logger()
    c = cfg.m3
    seed = cfg.get("seed", 0)
    set_seed(seed)

    cache = FeatureCache.load(f"{cfg.paths.cache}/{c.dataset}/{cfg.backbone.name}")
    emb = cache.embeddings.to(device).float()
    label_key = c.get("label_key", "category")
    labels_all = cache.labels(label_key).to(device).long()
    classes, train_blocks, test_blocks = class_incremental_split(
        cache, label_key=label_key, test_frac=c.get("test_frac", 0.2)
    )
    T = len(classes)

    model = OnlineLearner(cache.feat_dim, T, use_adapter=c.get("use_adapter", True),
                          hidden=c.get("hidden", 256)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=c.get("adapter_lr", 5e-4),
                          momentum=c.get("momentum", 0.9))
    initial_hash = hashlib.sha256()
    for parameter in model.parameters():
        initial_hash.update(parameter.detach().cpu().numpy().tobytes())
    sentinel = DriftSentinel(quantile=c.get("quantile", 0.95), warmup=c.get("warmup", 10),
                             min_threshold=c.get("min_threshold", 0.6), min_gap=c.get("min_gap", 3),
                             ref_mode=c.get("ref_mode", "previous"),     # CANONICAL two-window MMD d
                             ent_weight=c.get("ent_weight", 0.0),        # entropy = ablation only
                             seed=seed)
    mem = PrototypeMemory(cache.feat_dim, budget=c.get("proto_budget", 20),
                          per_concept=c.get("per_concept", 2), novelty_dist=c.get("novelty_dist", 8.0),
                          merge_dist=c.get("merge_dist", 2.0), replay_noise=c.get("replay_noise", 0.1),
                          device=device)

    use_replay = c.get("use_replay", True)
    drift_gate_growth = c.get("drift_gate_growth", True)
    event_triggered = c.get("event_triggered", False)
    active_windows = c.get("active_windows", 8)
    bs = c.get("batch_size", 32)
    steps = c.get("sgd_steps", 2)
    rgen = torch.Generator(device=device).manual_seed(seed)

    # P0-1 COUPLING ISOLATION: does the SINGLE shared drift score d actually help, vs each module
    # firing on its own independent trigger?  shared  = M2 trigger AND M3 growth both gated by M1 d
    # (the paper's novelty);  decoupled = M2 fires on its OWN prediction-uncertainty (or fixed cadence)
    # and M3 grows on its OWN nearest-prototype novelty distance (M1 d ignored);  partial = M2+M3 share
    # d (M4 is the only decoupled module -- identical to shared for this non-federated CORe50 loop).
    coupling = c.get("coupling", "shared")
    assert coupling in ("shared", "decoupled", "partial"), coupling
    decouple_m2 = bool(c.get("decouple_m2", coupling == "decoupled"))
    decouple_m3 = bool(c.get("decouple_m3", coupling == "decoupled"))
    m2_indep = c.get("decoupled_m2", "uncertainty")   # uncertainty | cadence
    m2_cadence = int(c.get("decoupled_cadence", 12))
    ent_q = c.get("decoupled_ent_quantile", 0.95)
    ent_hist: deque[float] = deque(maxlen=200)
    ent_last_fire = -(10 ** 9)

    preq = PrequentialAccuracy()
    R = [[0.0] * T for _ in range(T)]
    drift_events = 0
    detector_drift_events = 0
    updates_done = 0
    total_batches = 0
    active_left = active_windows if event_triggered else 0   # bootstrap the first concept
    batch_lengths = [(len(rows) + bs - 1) // bs for rows in train_blocks]
    if forced_update_schedule is not None and len(forced_update_schedule) != sum(batch_lengths):
        raise ValueError("forced schedule length must equal the complete training batch count")
    update_trace = []
    class_update_counts = []
    seen_categories = set()
    torch.cuda.synchronize(device)
    loop_start = time.perf_counter()

    for i in range(T):
        class_updates_start = updates_done
        rows = train_blocks[i]
        for start in range(0, len(rows), bs):
            total_batches += 1
            sel = rows[start : start + bs]
            x, y = emb[sel], labels_all[sel]
            categories = set(y.unique().tolist())
            first_category = bool(categories - seen_categories)
            seen_categories.update(categories)

            # M1: canonical d = two-window MMD (ref_mode=previous). logits/prototypes are passed
            # so the prototype-distance / entropy ABLATIONS switch on by config alone (ignored here).
            with torch.no_grad():
                logits = model(x)
            reading = sentinel.update(x, logits=logits, prototypes=mem.P)
            detector_drift_events += int(reading.is_drift)

            # prequential: predict before updating on this batch
            preq.update(int((logits.argmax(1) == y).sum()), len(sel))

            # M3 growth: shared -> gated by M1 drift d; decoupled -> M3's OWN nearest-prototype
            # novelty (allow_grow=True lets PrototypeMemory.novelty_dist decide, independent of d).
            allow_grow = True if decouple_m3 else (reading.is_drift or not drift_gate_growth)
            mem.update(x, y, allow_grow=allow_grow)

            # M2 trigger: shared -> M1 drift d (or a new concept); decoupled -> M2's OWN signal
            # (running-quantile on prediction-entropy, or a fixed cadence). Coupling (a) under test.
            if decouple_m2:
                if m2_indep == "cadence":
                    fire = (total_batches % m2_cadence == 0)
                else:
                    p = torch.softmax(logits, dim=1)
                    ent = float((-(p * (p + 1e-12).log()).sum(1)).mean() / math.log(max(2, T)))
                    thr = (float(torch.tensor(list(ent_hist)).quantile(ent_q))
                           if len(ent_hist) >= sentinel.warmup else 1.0)
                    fire = (ent > thr) and (total_batches - ent_last_fire) > sentinel.min_gap
                    ent_hist.append(ent)
                    if fire:
                        ent_last_fire = total_batches
            else:
                fire = reading.is_drift
            # Shared bootstrap for all learning-trigger arms. A M3-only growth
            # intervention must not create extra M2 events via prototype count.
            fire = fire or first_category
            if fire:
                drift_events += 1
                active_left = active_windows

            do_update = (not event_triggered) or (active_left > 0)
            if forced_update_schedule is not None:
                do_update = bool(forced_update_schedule[total_batches - 1])
            update_trace.append(bool(do_update))
            if do_update:
                replay = mem.replay(bs, generator=rgen) if use_replay else None
                online_update(model, opt, x, y, steps=steps, replay=replay)
                updates_done += 1
                active_left = max(0, active_left - 1)
        class_update_counts.append(updates_done - class_updates_start)
        for j in range(T):
            R[i][j] = _eval_rows(model, emb, labels_all, test_blocks[j])
        log.info("after exp %d: seen-acc=%.3f | protos=%d drift=%d",
                 i, sum(R[i][: i + 1]) / (i + 1), len(mem), drift_events)

    torch.cuda.synchronize(device)
    loop_seconds = time.perf_counter() - loop_start
    tensor_bytes = lambda values: sum(value.numel() * value.element_size() for value in values)
    optimizer_tensors = [value for state in opt.state.values() for value in state.values() if torch.is_tensor(value)]
    m = compute_cl_metrics(R)
    result = {
        "run_id": run_id, "module": "M3_prototype_memory", "phase": 4,
        "dataset": c.dataset, "label_key": label_key, "n_classes": T,
        "use_replay": use_replay, "drift_gate_growth": drift_gate_growth,
        "event_triggered": event_triggered, "coupling": coupling,
        "decouple_m2": decouple_m2, "decouple_m3": decouple_m3,
        "model_initial_sha256": initial_hash.hexdigest(),
        "first_category_bootstrap_in_all_arms": True,
        "forced_update_schedule": forced_update_schedule is not None,
        "prequential_online_acc": preq.value,
        "avg_accuracy": m.avg_accuracy, "bwt": m.bwt, "forgetting": m.forgetting,
        "final_per_experience": m.final_per_experience,
        "n_prototypes": len(mem), "proto_grow_events": mem.n_grow_events,
        "proto_merge_events": mem.n_merge_events, "drift_events": drift_events,
        "m1_drift_events": detector_drift_events,
        "adaptation_trigger_events": drift_events,
        "legacy_drift_events_field_counts_adaptation_triggers": True,
        "proto_eviction_events": mem.n_eviction_events,
        "updates_done": updates_done, "total_batches": total_batches,
        "update_fraction": updates_done / max(1, total_batches),
        "acc_matrix": R,
        "update_trace": update_trace, "class_batch_lengths": batch_lengths,
        "class_update_counts": class_update_counts,
        "resource_accounting": {
            "model_parameter_bytes": tensor_bytes(model.parameters()),
            "optimizer_state_tensor_bytes": tensor_bytes(optimizer_tensors),
            "gradient_buffer_bytes": tensor_bytes(p.grad for p in model.parameters() if p.grad is not None),
            "prototype_vector_bytes": tensor_bytes([mem.P]),
            "prototype_label_bytes": tensor_bytes([mem.label]),
            "prototype_count_bytes": tensor_bytes([mem.count]),
            "loaded_gpu_features_bytes": tensor_bytes([emb]),
            "drift_reference_tensor_bytes": tensor_bytes([sentinel.reference]) if sentinel.reference is not None else 0,
            "drift_python_history_bytes": sum(sys.getsizeof(h) + sum(sys.getsizeof(v) for v in h)
                                               for h in (sentinel.d_hist, sentinel._raw_hist)),
            "cached_loop_and_evaluation_seconds": loop_seconds,
            "optimizer_step_calls": updates_done * steps,
            "feature_extraction_included": False,
            "timing_scope": "shared GPU; descriptive only; includes monitoring, memory maintenance, adaptation and repeated evaluation",
        },
    }
    rp = RunPaths(module="M3_prototype_memory", run_id=run_id).make()
    rp.write_metrics(result)
    torch.save({"model": model.state_dict(), "prototypes": mem.P.cpu(),
                "proto_labels": mem.label.cpu()}, rp.checkpoints / "model.pt")
    log.info("M3 loop: online=%.3f avg_acc=%.3f BWT=%.3f forgetting=%.3f | protos=%d upd=%.2f",
             preq.value, m.avg_accuracy, m.bwt, m.forgetting, len(mem), result["update_fraction"])
    if wandb_run is not None:
        wandb_run.log({k: result[k] for k in ("avg_accuracy", "bwt", "forgetting", "n_prototypes")})
    print(json.dumps({k: v for k, v in result.items() if k not in {"acc_matrix", "update_trace"}}, indent=2))
    return result
