"""New M1--M6 protected-moment/async study, CUDA only, development videos held out.

Anomaly labels are read solely by evaluate(), AFTER the label-free loop returns.
All raw score/attack outputs are PUBLIC BENCHMARK evaluations, not DP audit exports.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import torch
import torch.nn.functional as F

from sentinel.critical_revision.privacy import (DisjointMomentSanitizer, ProtectedMoments,
    rho_from_epsilon, epsilon_from_rho)
from sentinel.critical_revision.pipeline import LoopConfig, run_loop
from sentinel.critical_revision.normality import NormalityLearner, MomentMemory
from sentinel.utils import get_device, set_seed


METHODS = ["frozen", "local_always", "local_gated", "sync_gated", "async_every",
           "async_gated", "async_clustered", "shared_async"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_recordwise(features, dim, device):
    gen = torch.Generator(device=device).manual_seed(20261020)
    public = torch.randn(features.shape[1], dim, generator=gen, device=device)
    public = torch.linalg.qr(public, mode="reduced").Q
    projected = F.normalize(features.to(device).float(), dim=1) @ public
    return F.normalize(projected, dim=1), sha_tensor(public)


def sha_tensor(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_data(cache, args, device):
    tr = torch.load(cache / "train_emb.pt", map_location="cpu", weights_only=False)
    te = torch.load(cache / "test_emb.pt", map_location="cpu", weights_only=False)
    train, projection_hash = project_recordwise(tr, args.dim, device)
    test, other_hash = project_recordwise(te, args.dim, device)
    assert projection_hash == other_hash
    trm = torch.load(cache / "train_meta.pt", map_location="cpu", weights_only=False)
    tem = torch.load(cache / "test_meta.pt", map_location="cpu", weights_only=False)
    key = "video" if "video" in trm else "clip"
    train_video, test_video = trm[key], tem[key]
    videos = sorted(test_video.unique().tolist())
    development = videos[::5]  # public IDs only; never anomaly counts.
    selected = development if args.pilot else [v for v in videos if v not in set(development)]
    return {"train": train, "test": test, "train_video": train_video,
            "test_video": test_video, "selected_test_videos": selected,
            "development_videos": development, "projection_hash": projection_hash,
            "cache": cache, "key": key}


def prepare(data, args, epsilon, seed, directory):
    """One immutable randomization per block reused by EVERY method in this cohort."""
    protected_path = directory / "protected_moments.pt"
    ledger_path = directory / "privacy_ledger.json"
    directory.mkdir(parents=True, exist_ok=True)
    if args.protected_input_root is not None:
        prior = args.protected_input_root / directory.name
        source_hash = json.loads((prior / "frozen.json").read_text())["privacy"]["protected_moment_cache_sha256"]
        assert sha(prior / "protected_moments.pt") == source_hash
        prior_partition = json.loads((args.protected_input_root / (data["cache"].parents[0].name + "_partition.json")).read_text())
        assert prior_partition["projection_sha256"] == data["projection_hash"]
        assert prior_partition["selected_test_video_ids"] == data["selected_test_videos"]
        for name, expected in prior_partition["input_sha256"].items():
            assert sha(data["cache"] / name) == expected
        shutil.copyfile(prior / "protected_moments.pt", protected_path)
        shutil.copyfile(prior / "privacy_ledger.json", ledger_path)
    existing = protected_path.exists()
    if existing:
        records = torch.load(protected_path, map_location=data["train"].device, weights_only=False)
        ledger = json.loads(ledger_path.read_text())
        assert ledger["epsilon_per_record"] == epsilon
        assert ledger["public_block_size"] == args.block_size
        assert ledger["delta"] == args.delta
        sanitizer = None
    else:
        records = {}
        sanitizer = DisjointMomentSanitizer(args.block_size, epsilon, args.delta)
    bootstrap, calibration = [[] for _ in range(args.clients)], [[] for _ in range(args.clients)]
    streams = [[] for _ in range(args.clients)]
    member_rows, heldout_rows = {}, {}

    def release(split, rows, key):
        if existing:
            saved = records[key]
            return ProtectedMoments(key, saved["mean"], saved["second"])
        value = sanitizer.release(key, tuple((split, int(i)) for i in rows), data[split][rows.to(data[split].device)])
        records[key] = {"mean": value.mean, "second": value.second}
        return value

    train_ids = sorted(data["train_video"].unique().tolist())
    for rank, video in enumerate(train_ids):
        cid = rank % args.clients
        rows = torch.nonzero(data["train_video"] == video, as_tuple=True)[0]
        member_rows[video], heldout_rows[video] = [], []
        for block, start in enumerate(range(0, len(rows), args.block_size)):
            selected = rows[start:start + args.block_size]
            if block % 5 == 4:
                # Never privatized, calibrated on or fitted: matched-video MIA control.
                heldout_rows[video].extend(selected.tolist())
                continue
            value = release("train", selected, f"train_v{video}_b{block}")
            if block % 5 == 0:
                calibration[cid].append(value)
            else:
                bootstrap[cid].append(value)
                member_rows[video].extend(selected.tolist())
    for rank, video in enumerate(sorted(data["test_video"].unique().tolist())):
        if video not in set(data["selected_test_videos"]):
            continue
        cid = rank % args.clients
        rows = torch.nonzero(data["test_video"] == video, as_tuple=True)[0]
        for block, start in enumerate(range(0, len(rows), args.block_size)):
            selected = rows[start:start + args.block_size]
            if args.pilot and len(streams[cid]) >= args.pilot_windows:
                break
            value = release("test", selected, f"test_v{video}_b{block}")
            streams[cid].append((value, data["test"][selected.to(data["test"].device)], selected))
    if not existing:
        ledger = sanitizer.ledger()
        ledger["privacy_scope"] = "one protected deployment transcript; raw utility/attack benchmark metrics excluded"
        torch.save(records, protected_path)
        ledger_path.write_text(json.dumps(ledger, indent=2))
    ledger["protected_moment_cache_sha256"] = sha(protected_path)
    return bootstrap, calibration, streams, ledger, member_rows, heldout_rows


def evaluate(loop, data, member_rows, heldout_rows):
    # This function is outside the protected loop and is never called by learning.
    labels = torch.load(data["cache"] / "test_labels.pt", map_location="cpu", weights_only=False).numpy()
    rows = torch.cat([o["rows"] for o in loop["local_query_outputs"]]).numpy()
    scores = torch.cat([o["scores"] for o in loop["local_query_outputs"]]).numpy()
    assert len(np.unique(rows)) == len(rows) and np.isfinite(scores).all()
    y = labels[rows]
    metrics = {"evaluated_frames": len(rows), "auc": None, "ap": None}
    if len(np.unique(y)) == 2:
        metrics.update(auc=float(roc_auc_score(y, scores)), ap=float(average_precision_score(y, scores)))
    block_labels = np.array([int(labels[o["rows"].numpy()].any()) for o in loop["local_query_outputs"]])
    block_scores = np.array([o["protected_expected_nll"] for o in loop["local_query_outputs"]])
    block_alarms = np.array([o["protected_alarm"] for o in loop["local_query_outputs"]], dtype=bool)
    tp = int((block_alarms & (block_labels == 1)).sum())
    fp = int((block_alarms & (block_labels == 0)).sum())
    fn = int((~block_alarms & (block_labels == 1)).sum())
    metrics["protected_block_alerts"] = {"target": "at least one annotated anomaly in the public block",
        "auc": float(roc_auc_score(block_labels, block_scores)) if len(np.unique(block_labels)) == 2 else None,
        "ap": float(average_precision_score(block_labels, block_scores)) if len(np.unique(block_labels)) == 2 else None,
        "tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / max(1, 2 * tp + fp + fn)}
    metrics["updated_anomaly_frames"] = sum(int(labels[o["rows"].numpy()].sum()) for o in loop["local_query_outputs"] if o["did_update"])
    metrics["updated_frames"] = sum(len(o["rows"]) for o in loop["local_query_outputs"] if o["did_update"])
    metrics["updated_anomaly_fraction"] = metrics["updated_anomaly_frames"] / max(1, metrics["updated_frames"])
    per_video = {}
    for video in sorted(np.unique(data["test_video"][rows].numpy())):
        take = data["test_video"][rows].numpy() == video
        yt, st = y[take], scores[take]
        per_video[str(video)] = {"frames": int(take.sum()), "auc": float(roc_auc_score(yt, st)) if len(np.unique(yt)) == 2 else None}
    metrics["per_video"] = per_video
    # A measured score attack using within-training-video held-out normal blocks.
    members, controls = [], []
    for video in member_rows:
        count = min(len(member_rows[video]), len(heldout_rows[video]), 128)
        if count:
            for target, source in ((members, member_rows[video]), (controls, heldout_rows[video])):
                target += [source[i] for i in np.linspace(0, len(source) - 1, count, dtype=int)]
    if members:
        candidates = torch.tensor(members + controls, device=data["train"].device)
        query = data["train"][candidates]
        vectors = loop["protected_server_models"] or loop["models"]
        model_scores = []
        for vector in vectors:
            model = NormalityLearner(query.shape[1]).to(query.device)
            model.load_vector(vector)
            model_scores.append(model.score_local(query))
        attack = -torch.stack(model_scores).min(0).values.cpu().numpy()
        membership = np.r_[np.ones(len(members)), np.zeros(len(controls))]
        auc = float(roc_auc_score(membership, attack))
        metrics["model_score_mia"] = {"auc": auc, "effective_auc": max(auc, 1 - auc),
                                       "members": len(members), "nonmembers": len(controls),
                                       "scope": "fixed score attack, matched normal videos; not an optimal attacker or a DP proof"}
        banks = [b for b in loop["protected_server_banks"] if b is not None]
        if banks:
            bank = torch.cat(banks)[:, :query.shape[1]]
            proto_attack = -torch.cdist(query, bank).topk(min(5, len(bank)), largest=False).values.mean(1).cpu().numpy()
            auc = float(roc_auc_score(membership, proto_attack))
            metrics["prototype_score_mia"] = {"auc": auc, "effective_auc": max(auc, 1 - auc),
                                               "members": len(members), "nonmembers": len(controls)}
    return metrics, {"rows": torch.from_numpy(rows), "scores": torch.from_numpy(scores), "labels": torch.from_numpy(y)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets-root", type=Path, default=Path("data"))
    parser.add_argument("--datasets", nargs="+", default=["avenue", "shanghaitech"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(15)))
    parser.add_argument("--epsilons", nargs="+", type=float, default=[2.0, 8.0, 0.0], help="zero denotes unprotected PUBLIC BENCHMARK comparator")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--pilot-windows", type=int, default=24)
    parser.add_argument("--protected-input-root", type=Path, help="reuse immutable matching development summaries; do not randomize again")
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--delta", type=float, default=1e-6)
    parser.add_argument("--delay-profile", choices=["light", "heterogeneous", "bursty"], default="heterogeneous")
    args = parser.parse_args()
    device = get_device()
    args.output.mkdir(parents=True, exist_ok=False)
    seeds = [9001] if args.pilot else args.seeds
    source = [p for p in Path("sentinel/critical_revision").glob("*.py")]
    source += [Path(__file__), Path("sentinel/modules/m1_drift_sentinel.py")]
    source = [p.resolve().relative_to(Path.cwd().resolve()) for p in source]
    protected_rho = len(seeds) * sum(rho_from_epsilon(e, args.delta) for e in args.epsilons if e > 0)
    protocol = {"stage": "development, excluded from primary evaluation" if args.pilot else "primary",
                "datasets": args.datasets, "seeds": seeds, "epsilons": args.epsilons, "methods": args.methods,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "source_sha256": {str(p): sha(p) for p in source},
                "composition_across_all_protected_cohorts_per_dataset": {"rho_upper_bound": protected_rho,
                    "epsilon_at_delta": epsilon_from_rho(protected_rho, args.delta), "delta": args.delta,
                    "scope": "worst-case shared training record; excludes independent earlier pilot/study releases; add their rho when combining",
                    "unprotected_comparator_joint_privacy": False},
                "supervision": "known-normal training initialization/calibration; no class/anomaly labels enter online adaptation; mixed evaluation stream is unlabeled to the loop",
                "setting": "four virtual clients from public video rank modulo four, whole-video sequences; constructed multi-video streams, not physical network or official benchmark",
                "evaluation": "block-prequential: score each raw frame locally before observing/adapting its current block; labels loaded only after run_loop returns",
                "limitations": ["cached frozen backbone, no timed decode/encoder in this runner", "frame-feature replacement DP, not person/video-level DP",
                    "OS-entropy finite-precision Gaussian implementation not certified", "local raw score/attack metrics not part of protected outbound transcript",
                    "dense downloads and initialization payload counted; upload gating is not total communication saving", "no native CLAP reproduction"]}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    for path in source:
        target = args.output / "used_sources" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    status = args.output / "status.json"
    completed = []
    try:
        for dataset in args.datasets:
            data = load_data(args.datasets_root / "cache" / dataset / "resnet18", args, device)
            (args.output / (dataset + "_partition.json")).write_text(json.dumps({"selected_test_video_ids": data["selected_test_videos"],
                "development_video_ids": data["development_videos"], "projection_sha256": data["projection_hash"],
                "input_sha256": {n: sha(data["cache"] / n) for n in ("train_emb.pt", "test_emb.pt", "train_meta.pt", "test_meta.pt", "test_labels.pt")}}, indent=2))
            for seed in seeds:
                for eps in args.epsilons:
                    cohort = args.output / f"{dataset}_s{seed}_eps{eps:g}"
                    start = time.perf_counter()
                    boot, cal, streams, ledger, members, controls = prepare(data, args, eps if eps > 0 else None, seed, cohort)
                    preprocessing_seconds = time.perf_counter() - start
                    for method in args.methods:
                        set_seed(seed)
                        status.write_text(json.dumps({"state": "running", "current": [dataset, seed, eps, method], "completed": completed}))
                        config = LoopConfig(method=method, dim=args.dim, delay_profile=args.delay_profile)
                        begin = time.perf_counter()
                        loop = run_loop(boot, cal, streams, config, seed)
                        elapsed = time.perf_counter() - begin
                        metrics, scores = evaluate(loop, data, members, controls)
                        result = {"dataset": dataset, "seed": seed, "epsilon_setting": eps if eps > 0 else None,
                                  "method": method, "config": asdict(config), "privacy": ledger,
                                  "metrics_public_benchmark_not_dp": metrics, "mechanisms": loop["summary"],
                                  "cached_pipeline_seconds": elapsed, "shared_cohort_preprocessing_seconds": preprocessing_seconds}
                        (cohort / (method + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False))
                        (cohort / (method + "_protected_client_trace.json")).write_text(json.dumps(loop["protected_client_trace"], indent=2, allow_nan=False))
                        (cohort / (method + "_protected_server_trace.json")).write_text(json.dumps(loop["protected_server_trace"], indent=2, allow_nan=False))
                        (cohort / (method + "_protected_alert_trace.json")).write_text(json.dumps(loop["protected_alert_trace"], indent=2, allow_nan=False))
                        torch.save(scores, cohort / (method + "_public_benchmark_scores.pt"))
                        torch.save({"models": loop["models"], "server_models": loop["protected_server_models"], "server_banks": loop["protected_server_banks"]},
                                   cohort / (method + "_protected_state.pt"))
                        completed.append([dataset, seed, eps, method])
                        print(json.dumps({"checkpoint": completed[-1], "auc": metrics["auc"], "updates": loop["summary"]["updates"],
                                          "stale_arrivals": loop["summary"]["stale_arrivals"], "seconds": elapsed}), flush=True)
            del data
        status.write_text(json.dumps({"state": "complete", "completed": completed}))
    except BaseException:
        status.write_text(json.dumps({"state": "failed", "completed": completed, "error": traceback.format_exc()}))
        raise


if __name__ == "__main__":
    main()
