"""R1: GENUINE multi-client federated green-trigger experiment (module `gtf`).

Not a x-K multiplier. Each of K clients runs its OWN staggered, non-IID recurring-concept CORe50
stream (independent concept walk + phase-offset change points), a local frozen-backbone adapter+head,
and its own energy-aware drift trigger with its own budget rho*. The adapter+head are aggregated
across clients by REAL periodic FedAvg every R batches — plain FedAvg, or FedDrift-style [ref 12]
model-similarity clustering (aggregate within clusters). Communication energy is charged at
aggregation rounds (upload+download per PARTICIPATING client), and a client only participates if it
locally updated since the last round — so a drift-aware trigger that fires less also transmits less.

Reports fleet accuracy vs fleet energy, homogeneous vs HETEROGENEOUS per-client budgets, and
federated vs local-only (does aggregation help under staggered non-IID drift, and where). All energy
is a FLOP/byte-based ESTIMATE (docs/ENERGY.md); GPU-only.

FEDCSV,<mode>,<agg>,<K>,<setting>,<seed>,<fleet_preq>,<fleet_final>,<upd_frac>,<adapt_J_fleet>,
       <total_J_fleet>,<gco2_fleet>,<detF1>,<rmse_scarce>,<rmse_generous>,<n_clusters>
(local-only vs federated is a cross-run comparison: aggregate=local vs aggregate=fedavg.)
"""
from __future__ import annotations

import torch
from omegaconf import DictConfig

from sentinel.data.stream import FeatureCache
from sentinel.energy import (EnergyConstants, EnergyLedger, bytes_params, flops_aggregate,
                             flops_feature_extract, flops_local_update)
from sentinel.eval.continual import PrequentialAccuracy
from sentinel.eval.drift import evaluate_drift_detection
from sentinel.federation.client import get_parameters, set_parameters
from sentinel.federation.server import aggregate
from sentinel.modules.m1_drift_sentinel import DriftSentinel
from sentinel.modules.m2_online_learner import OnlineLearner, online_update
from sentinel.modules.m3_prototype_memory import PrototypeMemory
from sentinel.triggers import EnergyTrigger
from sentinel.utils import set_seed
from sentinel.utils.logging import RunPaths, get_logger


class _Client:
    __slots__ = ("cid", "model", "opt", "trig", "led", "mem", "seq", "phase", "gen",
                 "rho", "cur", "fires", "cps", "preq", "updates")


@torch.no_grad()
def _eval_rows(model, emb, labels, rows, batch=4096) -> float:
    if len(rows) == 0:
        return float("nan")
    model.eval()
    correct = 0
    for s in range(0, len(rows), batch):
        sel = rows[s:s + batch]
        correct += int((model(emb[sel]).argmax(1) == labels[sel]).sum())
    model.train()
    return correct / len(rows)


def _cluster_by_model(parts, thresh_factor: float):
    """FedDrift-style: single-linkage clusters on head-weight L2 distance. Returns list of groups."""
    n = len(parts)
    if n <= 1:
        return [parts]
    vecs = [torch.cat([p.flatten() for p in get_parameters(cl.model)[-2:]]) for cl in parts]  # head w+b
    d = torch.zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            d[i, j] = d[j, i] = (vecs[i] - vecs[j]).norm()
    off = d[d > 0]
    if off.numel() == 0:
        return [parts]
    thresh = float(off.median()) * thresh_factor
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            if float(d[i, j]) <= thresh:
                parent[find(i)] = find(j)
    groups: dict[int, list] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(parts[i])
    return list(groups.values())


def run(cfg: DictConfig, device: torch.device, run_id: str, wandb_run=None) -> dict:
    log = get_logger()
    c = cfg.fed
    seed = cfg.get("seed", 0)
    set_seed(seed)

    cache = FeatureCache.load(f"{cfg.paths.cache}/{c.dataset}/{cfg.backbone.name}")
    emb = cache.embeddings.to(device).float()
    labels_all = cache.labels(c.get("label_key", "category")).to(device).long()
    fd = cache.feat_dim
    n_classes = int(labels_all.max()) + 1
    n_con = min(c.get("concepts", 8), n_classes)
    bs = c.get("batch_size", 32)
    hidden = c.get("hidden", 256)
    use_replay = bool(c.get("use_replay", False))

    # shared per-concept train/test split (deterministic; clients differ only in concept ORDER)
    ng0 = torch.Generator().manual_seed(seed)
    concs = list(range(n_con))
    tr_by, te_by = {}, {}
    for cc in concs:
        rows = torch.nonzero(labels_all == cc, as_tuple=True)[0]
        rows = rows[torch.randperm(len(rows), generator=ng0)]
        nt = max(bs, int(len(rows) * c.get("test_frac", 0.2)))
        te_by[cc], tr_by[cc] = rows[:nt], rows[nt:]
    test_rows = torch.cat([te_by[cc] for cc in concs])

    K = c.get("K", 13)
    n_seg, seg_len = c.get("n_segments", 24), c.get("seg_len", 12)
    R = int(c.get("rounds_R", 5))
    agg_mode = c.get("aggregate", "fedavg")          # fedavg | feddrift | local
    tmode = c.get("mode", "budget_ctrl")
    hetero = bool(c.get("hetero", False))
    setting = c.get("setting", "-")
    econst = EnergyConstants(e_flop_j=c.get("e_flop_j", 1e-11), e_bit_j=c.get("e_bit_j", 1e-7),
                             grid_gco2_per_kwh=c.get("grid_gco2_per_kwh", 475.0),
                             backbone_gflops=c.get("backbone_gflops", 0.6))
    lr, mom, steps = c.get("adapter_lr", 5e-4), c.get("momentum", 0.9), c.get("sgd_steps", 2)
    T_total = n_seg * seg_len

    def client_rho(cid):
        if not hetero:
            return c.get("rho_star", 0.1)
        return c.get("rho_scarce", 0.05) if cid < K // 2 else c.get("rho_generous", 0.3)

    trig_keys = ("ema_beta", "stage1_variant", "gate_percentile", "proxy_hist", "tau0", "eta",
                 "rho_window", "period", "p_random", "adwin_delta", "adwin_min_sub")
    clients = []
    for cid in range(K):
        gk = torch.Generator().manual_seed(seed * 10000 + cid * 7 + 1)
        seq, prev = [], -1
        for _ in range(n_seg):
            ch = [x for x in concs if x != prev]
            cc = ch[int(torch.randint(len(ch), (1,), generator=gk))]; seq.append(cc); prev = cc
        cl = _Client()
        cl.cid = cid
        cl.seq = seq
        cl.phase = int(torch.randint(0, seg_len, (1,), generator=gk))     # stagger change points
        cl.gen = torch.Generator().manual_seed(seed * 10000 + cid * 7 + 2)
        cl.rho = client_rho(cid)
        cl.model = OnlineLearner(fd, n_classes, use_adapter=c.get("use_adapter", True), hidden=hidden).to(device)
        cl.opt = torch.optim.SGD(cl.model.parameters(), lr=lr, momentum=mom)
        sent = DriftSentinel(ref_mode="previous", quantile=c.get("quantile", 0.95),
                             warmup=c.get("warmup", 10), min_threshold=c.get("min_threshold", 0.6),
                             min_gap=c.get("min_gap", 3), seed=seed + cid)
        tcfg = {k: c.get(k) for k in trig_keys if c.get(k, None) is not None}
        tcfg["rho_star"] = cl.rho
        cl.trig = EnergyTrigger(tmode, sent, fd, tcfg, seed=seed * 100 + cid)
        cl.led = EnergyLedger(econst)
        cl.mem = PrototypeMemory(fd, budget=c.get("proto_budget", 20), per_concept=c.get("per_concept", 2),
                                 novelty_dist=c.get("novelty_dist", 8.0), merge_dist=c.get("merge_dist", 2.0),
                                 replay_noise=c.get("replay_noise", 0.1), device=device) if use_replay else None
        cl.cur = None
        cl.fires, cl.cps = [], []
        cl.preq = PrequentialAccuracy()
        cl.updates = 0
        clients.append(cl)
    n_params = sum(p.numel() for p in clients[0].model.parameters())
    rgen = torch.Generator(device=device).manual_seed(seed)

    part_since_round: set[int] = set()
    n_clusters_seen = []
    for t in range(1, T_total + 1):
        for cl in clients:
            seg_idx = ((t - 1 + cl.phase) // seg_len) % n_seg
            cc = cl.seq[seg_idx]
            if cc != cl.cur:
                if cl.cur is not None:
                    cl.cps.append(t)
                cl.cur = cc
            tr = tr_by[cc]
            sel = tr[torch.randint(len(tr), (bs,), generator=cl.gen)].to(device)
            x, y = emb[sel], labels_all[sel]
            cl.led.add_flops("feature_extract", flops_feature_extract(bs, econst.backbone_gflops))
            with torch.no_grad():
                logits = cl.model(x)
            cl.preq.update(int((logits.argmax(1) == y).sum()), bs)
            reading = cl.trig.step(x, logits, cl.led)
            if reading.fire:
                cl.fires.append(t)
                if cl.mem is not None:
                    cl.mem.update(x, y, allow_grow=True)
                replay = cl.mem.replay(bs, generator=rgen) if cl.mem is not None else None
                online_update(cl.model, cl.opt, x, y, steps=steps, replay=replay)
                cl.led.add_flops("local_update", flops_local_update(fd, hidden, n_classes, bs, steps))
                cl.updates += 1
                part_since_round.add(cl.cid)
        # --- REAL FedAvg round every R batches ---
        if agg_mode != "local" and t % R == 0 and part_since_round:
            parts = [cl for cl in clients if cl.cid in part_since_round]
            groups = _cluster_by_model(parts, c.get("cluster_thresh", 0.6)) if agg_mode == "feddrift" else [parts]
            n_clusters_seen.append(len(groups))
            for group in groups:
                agg = aggregate([(get_parameters(cl.model), 1.0) for cl in group])
                for cl in group:
                    set_parameters(cl.model, agg)
                    cl.led.add_flops("aggregation", flops_aggregate(n_params, len(group)))
                    cl.led.add_comm_bytes(bytes_params(n_params) * 2)      # upload + download
            part_since_round.clear()

    # ---- fleet metrics ----
    preq_fed = [cl.preq.value for cl in clients]
    final_fed = [_eval_rows(cl.model, emb, labels_all, test_rows) for cl in clients]
    detf1 = [evaluate_drift_detection(sorted(cl.fires), sorted(cl.cps), tol=c.get("tol", 2)).f1 for cl in clients]
    esums = [cl.led.summary() for cl in clients]
    adapt_j_fleet = sum(e["adaptation_j"] for e in esums)
    total_j_fleet = sum(e["total_j"] for e in esums)
    gco2_fleet = sum(e["total_gco2"] for e in esums)
    upd_frac = sum(cl.updates for cl in clients) / (K * T_total)

    # per-group realised-rate tracking RMSE (hetero) — only meaningful for budget_ctrl
    def group_rmse(pred):
        vals = []
        for cl in clients:
            if pred(cl.rho) and cl.trig.rho_traj:
                errs = [(r - cl.rho) for r in cl.trig.rho_traj]
                vals.append((sum(e * e for e in errs) / len(errs)) ** 0.5)
        return sum(vals) / len(vals) if vals else float("nan")
    rmse_scarce = group_rmse(lambda r: r <= 0.1)
    rmse_gen = group_rmse(lambda r: r > 0.1)
    n_clusters = (sum(n_clusters_seen) / len(n_clusters_seen)) if n_clusters_seen else 1.0

    fleet_preq = sum(preq_fed) / K
    fleet_final = sum(final_fed) / K
    result = {
        "run_id": run_id, "module": "eval", "phase": 11, "dataset": c.dataset, "seed": seed,
        "experiment": "federated_drift", "trigger_mode": tmode, "aggregate": agg_mode, "K": K,
        "setting": setting, "hetero": hetero, "rounds_R": R, "n_segments": n_seg, "seg_len": seg_len,
        "n_params": n_params, "use_replay": use_replay,
        "fleet_prequential_acc": fleet_preq, "fleet_final_test_acc": fleet_final,
        "per_client_final_acc": final_fed, "per_client_preq": preq_fed,
        "update_fraction_fleet": upd_frac, "detection_f1_mean": sum(detf1) / K,
        "adapt_j_fleet": adapt_j_fleet, "total_j_fleet": total_j_fleet, "gco2_fleet": gco2_fleet,
        "per_client_total_j": [e["total_j"] for e in esums],
        "per_client_comm_j": [e["breakdown_j"].get("communication", 0.0) for e in esums],
        "per_client_update_frac": [cl.updates / T_total for cl in clients],
        "per_client_rho": [cl.rho for cl in clients],
        "rmse_scarce": rmse_scarce, "rmse_generous": rmse_gen, "mean_clusters": n_clusters,
        "notes": "GENUINE federated: K clients, staggered non-IID recurring-concept streams, REAL "
                 "FedAvg rounds every R batches, comm charged at aggregation. FLOP/byte energy ESTIMATE.",
    }
    RunPaths(module="eval", run_id=run_id).make().write_metrics(result)
    log.info("FED[%s/%s K=%d %s]: fleet_preq=%.3f fleet_final=%.3f upd=%.3f | adaptJ_fleet=%.0f gCO2=%.4f clusters=%.1f",
             tmode, agg_mode, K, setting, fleet_preq, fleet_final, upd_frac, adapt_j_fleet, gco2_fleet, n_clusters)
    print("FEDCSV,%s,%s,%d,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.6f,%.4f,%.5f,%.5f,%.2f" % (
        tmode, agg_mode, K, str(setting), seed, fleet_preq, fleet_final,
        upd_frac, adapt_j_fleet, total_j_fleet, gco2_fleet, sum(detf1) / K, rmse_scarce, rmse_gen, n_clusters))
    return result
