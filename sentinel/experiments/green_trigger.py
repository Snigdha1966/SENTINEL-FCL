"""Green-AI energy-aware trigger runner (module `gt`).

Runs the SAME CORe50 class-incremental closed loop as the journal loop (frozen ResNet-18 features,
identical stream/seeds/metrics) but drives M2 updates through a config-selectable trigger
(`sentinel.triggers.EnergyTrigger`) and accounts energy per operation (`sentinel.energy`). The
existing loop is untouched; `trigger.mode=fixed_mmd` reproduces its behaviour as the baseline.

Reports: avg_acc, forgetting, update_fraction, drift-detection F1 (fires vs class boundaries),
Stage-2 invocation fraction, and the full Joule/gCO2 energy breakdown per stream (~= per camera-day).
"""
from __future__ import annotations

import json

import torch
from omegaconf import DictConfig

from sentinel.data.stream import FeatureCache, class_incremental_split
from sentinel.energy import (EnergyConstants, EnergyLedger, bytes_params, flops_aggregate,
                             flops_feature_extract, flops_local_update)
from sentinel.eval.continual import PrequentialAccuracy, compute_cl_metrics
from sentinel.eval.drift import evaluate_drift_detection
from sentinel.modules.m1_drift_sentinel import DriftSentinel
from sentinel.modules.m2_online_learner import OnlineLearner, online_update
from sentinel.modules.m3_prototype_memory import PrototypeMemory
from sentinel.triggers import EnergyTrigger
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger


@torch.no_grad()
def _eval_rows(model, emb, labels, rows, batch=4096) -> float:
    if len(rows) == 0:
        return float("nan")
    model.eval()
    correct = 0
    for s in range(0, len(rows), batch):
        sel = rows[s:s + batch]
        correct += int((model(emb[sel]).argmax(1) == labels[sel]).sum())
    return correct / len(rows)


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.trigger
    seed = cfg.get("seed", 0)
    set_seed(seed)

    cache = FeatureCache.load(f"{cfg.paths.cache}/{c.dataset}/{cfg.backbone.name}")
    emb = cache.embeddings.to(device).float()
    labels_all = cache.labels(c.get("label_key", "category")).to(device).long()
    classes, train_blocks, test_blocks = class_incremental_split(cache, c.get("label_key", "category"),
                                                                 test_frac=c.get("test_frac", 0.2))
    T = len(classes); fd = cache.feat_dim
    hidden, n_classes = c.get("hidden", 256), T
    model = OnlineLearner(fd, T, use_adapter=c.get("use_adapter", True), hidden=hidden).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=c.get("adapter_lr", 5e-4), momentum=c.get("momentum", 0.9))
    n_params = sum(p.numel() for p in model.parameters())
    sentinel = DriftSentinel(ref_mode="previous", quantile=c.get("quantile", 0.95),
                             warmup=c.get("warmup", 10), min_threshold=c.get("min_threshold", 0.6),
                             min_gap=c.get("min_gap", 3), seed=seed)
    mem = PrototypeMemory(fd, budget=c.get("proto_budget", 20), per_concept=c.get("per_concept", 2),
                          novelty_dist=c.get("novelty_dist", 8.0), merge_dist=c.get("merge_dist", 2.0),
                          replay_noise=c.get("replay_noise", 0.1), device=device)

    econst = EnergyConstants(e_flop_j=c.get("e_flop_j", 1e-11), e_bit_j=c.get("e_bit_j", 1e-7),
                             grid_gco2_per_kwh=c.get("grid_gco2_per_kwh", 475.0),
                             backbone_gflops=c.get("backbone_gflops", 0.6))
    ledger = EnergyLedger(econst)
    tmode = c.get("mode", "fixed_mmd")
    trig_cfg = {k: c.get(k) for k in ("ema_beta", "stage1_variant", "gate_percentile", "proxy_hist",
                                      "tau0", "eta", "rho_star", "rho_window", "period", "p_random",
                                      "adwin_delta", "adwin_min_sub")
                if c.get(k, None) is not None}
    trigger = EnergyTrigger(tmode, sentinel, fd, trig_cfg, seed=seed)

    use_replay = c.get("use_replay", True)
    bs, steps = c.get("batch_size", 32), c.get("sgd_steps", 2)
    rgen = torch.Generator(device=device).manual_seed(seed)

    preq = PrequentialAccuracy()
    R = [[0.0] * T for _ in range(T)]
    gb, updates_done, total_batches, stage2_runs = 0, 0, 0, 0
    fires, cps = [], []

    # ---- DRIFTING stream (recurring concepts): D1-D4 + reviewer R2-R5 ----
    if c.get("stream_mode", "class_il") == "drift":
        ng = torch.Generator().manual_seed(seed)
        n_con = min(c.get("drift_concepts", T), T)
        n_seg, seg_len = c.get("drift_segments", 40), c.get("drift_seg_len", 25)
        abrupt = bool(c.get("drift_abrupt", True))             # R5: abrupt vs gradual transitions
        grad_len = int(c.get("drift_gradual_len", 4))          # R5: blend length for gradual drift
        concs = list(range(n_con))
        tr_by, te_by = {}, {}
        for cc in concs:                                   # per-concept train/test split
            rows = torch.nonzero(labels_all == cc, as_tuple=True)[0]
            rows = rows[torch.randperm(len(rows), generator=ng)]
            nt = max(bs, int(len(rows) * c.get("test_frac", 0.2)))
            te_by[cc], tr_by[cc] = rows[:nt], rows[nt:]
        seq, prev = [], -1                                 # recurring concept walk (no immediate repeat)
        for _ in range(n_seg):
            ch = [x for x in concs if x != prev]
            cc = ch[int(torch.randint(len(ch), (1,), generator=ng))]; seq.append(cc); prev = cc
        test_rows = torch.cat([te_by[cc] for cc in concs])
        total_planned = n_seg * seg_len
        boundaries = [si * seg_len + 1 for si in range(1, n_seg)]   # 1st batch (global idx) of each new concept
        if tmode == "oracle":                              # R4: perfect-placement schedule at matched budget
            obudget = int(round(c.get("oracle_rate", 0.05) * total_planned))
            trigger.configure_oracle(boundaries, total_planned, max(1, obudget))
        gbd = 0
        for si, cc in enumerate(seq):
            if si > 0:
                cps.append(gbd)                            # distribution shift = ground-truth change point
            tr = tr_by[cc]
            prev_cc = seq[si - 1] if si > 0 else cc
            for b in range(seg_len):
                gbd += 1; total_batches += 1
                if (not abrupt) and si > 0 and b < grad_len:   # R5 gradual: ramp old->new mixture
                    k_new = int(round(bs * (b + 1) / (grad_len + 1)))
                    sel_new = tr[torch.randint(len(tr), (k_new,), generator=ng)] if k_new > 0 else tr[:0]
                    trp = tr_by[prev_cc]
                    sel_old = trp[torch.randint(len(trp), (bs - k_new,), generator=ng)] if bs - k_new > 0 else trp[:0]
                    sel = torch.cat([sel_new, sel_old]).to(device)
                else:
                    sel = tr[torch.randint(len(tr), (bs,), generator=ng)].to(device)
                x, y = emb[sel], labels_all[sel]
                ledger.add_flops("feature_extract", flops_feature_extract(bs, econst.backbone_gflops))
                with torch.no_grad():
                    logits = model(x)
                preq.update(int((logits.argmax(1) == y).sum()), bs)   # prequential = stayed-adapted-ness
                reading = trigger.step(x, logits, ledger)
                if reading.stage2_ran:
                    stage2_runs += 1
                if reading.fire:
                    fires.append(gbd)
                    if use_replay:
                        mem.update(x, y, allow_grow=True)
                    replay = mem.replay(bs, generator=rgen) if use_replay else None
                    online_update(model, opt, x, y, steps=steps, replay=replay)
                    ledger.add_flops("local_update", flops_local_update(fd, hidden, n_classes, bs, steps))
                    ledger.add_flops("aggregation", flops_aggregate(n_params, 1))
                    ledger.add_comm_bytes(bytes_params(n_params)); updates_done += 1
        final_acc = _eval_rows(model, emb, labels_all, test_rows)
        det = evaluate_drift_detection(sorted(fires), sorted(cps), tol=c.get("tol", 2))
        esum = ledger.summary(); frames = total_batches * bs
        # R3: realised-rate tracking error vs rho* over time (RMSE) + peak overshoot during the run
        rho_star_v = c.get("rho_star", None); track = trigger.rho_traj
        if track and rho_star_v is not None:
            import math as _m
            _e = [(r - float(rho_star_v)) for r in track]
            track_rmse = _m.sqrt(sum(v * v for v in _e) / len(_e))
            rate_overshoot = max(0.0, max(track) - float(rho_star_v))
        else:
            track_rmse, rate_overshoot = float("nan"), float("nan")
        result = {
            "run_id": run_id, "module": "eval", "phase": 10, "dataset": c.dataset, "seed": seed,
            "stream_mode": "drift", "trigger_mode": tmode, "rho_star": c.get("rho_star", None),
            "use_replay": use_replay, "drift_concepts": n_con, "drift_segments": n_seg, "drift_seg_len": seg_len,
            "drift_abrupt": abrupt, "n_change_points": len(cps),
            "eta": c.get("eta", None), "rho_window": c.get("rho_window", None),
            "avg_accuracy": preq.value, "prequential_online_acc": preq.value, "final_test_acc": final_acc,
            "forgetting": float(1.0 - final_acc),
            "updates_done": updates_done, "total_batches": total_batches,
            "update_fraction": updates_done / max(1, total_batches),
            "stage2_fraction": stage2_runs / max(1, total_batches),
            "detection_f1": det.f1, "detection_latency": det.mean_latency,
            "track_rmse": track_rmse, "rate_overshoot": rate_overshoot,
            "n_prototypes": len(mem), "n_params": n_params, "frames": frames, "energy": esum,
            "total_j_per_camera_day": esum["total_j"], "adaptation_j_per_camera_day": esum["adaptation_j"],
            "total_gco2_per_camera_day": esum["total_gco2"], "adaptation_gco2_per_camera_day": esum["adaptation_gco2"],
            "tau_trajectory": trigger.tau_traj, "rho_trajectory": trigger.rho_traj,
            "notes": "DRIFTING recurring-concept stream; prequential acc = how adapted the model stayed as it drifted. "
                     "use_replay off by default so the trigger's TIMING (not M3 retention) is what is tested. "
                     "FLOP-based energy estimate (docs/ENERGY.md).",
        }
        rp = RunPaths(module="eval", run_id=run_id).make(); rp.write_metrics(result)
        log.info("GTdrift[%s rho*=%s repl=%s]: preq=%.3f final=%.3f upd=%.3f detF1=%.3f rmse=%.3f | adapt_J=%.1f gCO2=%.4f",
                 tmode, str(c.get("rho_star", "-")), use_replay, preq.value, final_acc, result["update_fraction"],
                 det.f1, track_rmse, esum["adaptation_j"], esum["adaptation_gco2"])
        # GTCSV: fields 3..11 as before (green_drift_analysis reads [3:12]); fields 12..14 appended for R3/R5
        print("GTCSV,%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.6f,%d,%.5f,%.5f,%d" % (
            tmode, str(c.get("rho_star", "-")), seed, preq.value, 1.0 - final_acc, result["update_fraction"],
            result["stage2_fraction"], det.f1, esum["adaptation_j"], esum["total_j"], esum["adaptation_gco2"], frames,
            track_rmse, rate_overshoot, len(cps)))
        return result

    for i in range(T):
        rows = train_blocks[i]
        if i > 0:
            cps.append(gb)                         # ground-truth change point = new class block
        for start in range(0, len(rows), bs):
            total_batches += 1; gb += 1
            sel = rows[start:start + bs]
            x, y = emb[sel], labels_all[sel]
            ledger.add_flops("feature_extract", flops_feature_extract(len(sel), econst.backbone_gflops))
            with torch.no_grad():
                logits = model(x)
            preq.update(int((logits.argmax(1) == y).sum()), len(sel))

            reading = trigger.step(x, logits, ledger)
            if reading.stage2_ran:
                stage2_runs += 1
            if reading.fire:
                fires.append(gb)
                mem.update(x, y, allow_grow=True)   # grow on fire (novelty-gated internally)
                replay = mem.replay(bs, generator=rgen) if use_replay else None
                online_update(model, opt, x, y, steps=steps, replay=replay)
                ledger.add_flops("local_update", flops_local_update(fd, hidden, n_classes, len(sel), steps))
                ledger.add_flops("aggregation", flops_aggregate(n_params, 1))
                ledger.add_comm_bytes(bytes_params(n_params))   # transmit the update on fire
                updates_done += 1
        for j in range(T):
            R[i][j] = _eval_rows(model, emb, labels_all, test_blocks[j])

    m = compute_cl_metrics(R)
    det = evaluate_drift_detection(sorted(fires), sorted(cps), tol=c.get("tol", 2))
    esum = ledger.summary()
    frames = total_batches * bs
    result = {
        "run_id": run_id, "module": "eval", "phase": 10, "dataset": c.dataset, "seed": seed,
        "trigger_mode": tmode, "rho_star": c.get("rho_star", None),
        "avg_accuracy": m.avg_accuracy, "forgetting": m.forgetting, "bwt": m.bwt,
        "prequential_online_acc": preq.value,
        "updates_done": updates_done, "total_batches": total_batches,
        "update_fraction": updates_done / max(1, total_batches),
        "stage2_fraction": stage2_runs / max(1, total_batches),
        "detection_f1": det.f1, "detection_latency": det.mean_latency,
        "n_prototypes": len(mem), "n_params": n_params, "frames": frames,
        "energy": esum,
        "total_j_per_camera_day": esum["total_j"], "adaptation_j_per_camera_day": esum["adaptation_j"],
        "total_gco2_per_camera_day": esum["total_gco2"], "adaptation_gco2_per_camera_day": esum["adaptation_gco2"],
        "tau_trajectory": trigger.tau_traj, "rho_trajectory": trigger.rho_traj,
        "acc_matrix": R,
        "notes": "FLOP-based ENERGY ESTIMATE (not wall-plug); constants in docs/ENERGY.md. adaptation_j = "
                 "gate+MMD+update+aggregation+comm (the trigger's lever); feature_extract is the fixed "
                 "always-on inference cost. One CORe50 stream ~= one camera-day.",
    }
    rp = RunPaths(module="eval", run_id=run_id).make()
    rp.write_metrics(result)
    log.info("GT[%s rho*=%s]: acc=%.3f forget=%.3f upd=%.3f stage2=%.3f detF1=%.3f | adapt_J=%.2f tot_J=%.1f gCO2=%.4f",
             tmode, str(c.get("rho_star", "-")), m.avg_accuracy, m.forgetting, result["update_fraction"],
             result["stage2_fraction"], det.f1, esum["adaptation_j"], esum["total_j"], esum["adaptation_gco2"])
    # compact machine-readable line for sweeps (parsed by the E1/E2/E3/E5 harness)
    print("GTCSV,%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.6f,%d" % (
        tmode, str(c.get("rho_star", "-")), seed, m.avg_accuracy, m.forgetting, result["update_fraction"],
        result["stage2_fraction"], det.f1, esum["adaptation_j"], esum["total_j"], esum["adaptation_gco2"],
        frames))
    print(json.dumps({k: v for k, v in result.items() if k not in ("acc_matrix", "tau_trajectory", "rho_trajectory")}, indent=2))
    return result
