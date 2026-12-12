"""Verify complete critical studies and analyze the prespecified 40-contrast family."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sentinel.utils import get_device


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def estimate(values):
    array = np.asarray(values, dtype=float)
    assert len(array) and np.isfinite(array).all()
    result = {"n": len(array), "mean": float(array.mean()), "range": [float(array.min()), float(array.max())],
              "zero_seed_variation": bool(np.all(array == array[0]))}
    rng = np.random.default_rng(20261020)
    draws = array[rng.integers(len(array), size=(10000, len(array)))].mean(1)
    result["ci95_percentile_seed_variation_not_population"] = np.percentile(draws, [2.5, 97.5]).tolist()
    return result


def contrast(name, a, b, dataset, budget):
    difference = np.asarray(a) - np.asarray(b)
    constant = bool(np.all(difference == difference[0]))
    if np.all(difference == 0):
        t, w = 1.0, 1.0
    elif constant:
        t, w = None, None
    else:
        t = float(stats.ttest_rel(a, b).pvalue)
        w = float(stats.wilcoxon(difference, zero_method="zsplit", alternative="two-sided").pvalue)
    return {"name": name, "dataset": dataset, "epsilon_setting": budget,
            "difference": estimate(difference), "seed_differences": difference.tolist(),
            "t_p_two_sided": t, "wilcoxon_p_two_sided": w,
            "untestable_constant_difference": constant and difference[0] != 0}


def holm(rows):
    for field in ("t_p_two_sided", "wilcoxon_p_two_sided"):
        order = np.argsort([r[field] if r[field] is not None else 1.0 for r in rows])
        running = 0.0
        for rank, index in enumerate(order):
            row = rows[index]
            p = row[field] if row[field] is not None else 1.0
            running = max(running, min(1.0, p * (len(rows) - rank)))
            row[field + "_global_holm"] = running if row[field] is not None else None


def verify_run(root, cohort, result, config):
    mechanisms = result["mechanisms"]
    client = json.loads((cohort / (result["method"] + "_protected_client_trace.json")).read_text())
    trace = json.loads((cohort / (result["method"] + "_protected_server_trace.json")).read_text())
    alerts = json.loads((cohort / (result["method"] + "_protected_alert_trace.json")).read_text())
    assert len(client) == mechanisms["windows"]
    assert sum(r["did_update"] for r in client) == mechanisms["updates"]
    assert sum(r["optimizer_steps"] for r in client) == mechanisms["optimizer_steps"]
    assert sum(r["prototypes_after"] > r["prototypes_before"] for r in client) == mechanisms["online_prototype_growth_events"]
    for r in client:
        assert 0 <= r["d"] <= 1 and r["prototypes_after"] <= config["memory_budget"]
        if r["did_update"]:
            assert r["admitted"]
            if result["method"] not in {"local_always", "async_every"}:
                assert r["drift_event"]
    assert len(trace) == mechanisms["stream_upload_packets"]
    assert len(alerts) == mechanisms["protected_alert_messages"]
    assert sum(r["payload_bytes"] for r in alerts) == mechanisms["protected_alert_payload_bytes"]
    assert all(a["arrival_time"] >= a["dispatch_time"] and 0 <= a["protected_drift"] <= 1 for a in alerts)
    assert all(alerts[i]["arrival_time"] <= alerts[i + 1]["arrival_time"] for i in range(len(alerts) - 1))
    for r in trace:
        assert r["arrival_time"] >= r["dispatch_time"]
        assert r["model_version_staleness"] == r["server_version_before"] - r["base_version"] >= 0
        assert r["server_version_after"] == r["server_version_before"] + int(r["accepted"])
        if "attribution_projection" in r:
            assert np.isclose(r["attribution_projection"], r["applied_update_norm"], atol=1e-5)
    if result["method"].startswith("async") or result["method"] == "shared_async":
        assert all(trace[i]["arrival_time"] <= trace[i + 1]["arrival_time"] for i in range(len(trace) - 1))
    if result["method"] in {"async_gated", "async_clustered", "shared_async"}:
        assert len(trace) == mechanisms["updates"]
    if result["method"] in {"sync_gated", "async_every", "async_gated", "async_clustered", "shared_async"}:
        assert len(alerts) == mechanisms["windows"]
    groups = 2 if result["method"] in {"sync_gated", "async_clustered", "shared_async"} else 1
    # The client selects a cluster by inspecting ALL candidate server models.
    # The original counter included only its selected model + bank. Audit the
    # additional candidate vectors explicitly, without changing any model run.
    selection_bytes = (groups - 1) * 2 * config["dim"] * 4 * mechanisms["windows"]
    return {"run": [result["dataset"], result["seed"], result["epsilon_setting"], result["method"]],
            "mechanism_checks_passed": True,
            "nonzero_parameter_update_windows": sum(r["did_update"] and r["parameter_delta_norm"] > 0 for r in client),
            "additional_candidate_model_download_bytes": selection_bytes,
            "application_payload_bytes": mechanisms["initialization_payload_bytes"] + mechanisms["stream_upload_payload_bytes"]
                 + mechanisms["stream_download_model_bytes"] + mechanisms["protected_alert_payload_bytes"] + selection_bytes}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    get_device()
    root = args.input
    protocol = json.loads((root / "protocol.json").read_text())
    status = json.loads((root / "status.json").read_text())
    expected = [[d, s, e, m] for d in protocol["datasets"] for s in protocol["seeds"]
                for e in protocol["epsilons"] for m in protocol["methods"]]
    assert status["state"] == "complete" and status["completed"] == expected, "require every prescribed identity"
    for path, expected_hash in protocol["source_sha256"].items():
        relative = Path(path)
        if relative.is_absolute():
            relative = relative.relative_to(Path.cwd())
        assert sha(root / "used_sources" / relative) == expected_hash, str(relative)
    records, checks, hashes, cache_hashes, audits = {}, [], {}, {}, {}
    for dataset, seed, eps, method in expected:
        cohort = root / f"{dataset}_s{seed}_eps{eps:g}"
        path = cohort / (method + ".json")
        record = json.loads(path.read_text())
        assert record["dataset"] == dataset and record["seed"] == seed and record["method"] == method
        assert record["epsilon_setting"] == (eps if eps > 0 else None)
        cache_path = cohort / "protected_moments.pt"
        if str(cache_path) not in cache_hashes:
            cache_hashes[str(cache_path)] = sha(cache_path)
        assert cache_hashes[str(cache_path)] == record["privacy"]["protected_moment_cache_sha256"]
        check = verify_run(root, cohort, record, record["config"])
        checks.append(check)
        audits[dataset, seed, eps, method] = check
        records[dataset, seed, eps, method] = record
        hashes[str(path.relative_to(root))] = sha(path)
    tables, comparisons = {}, []
    contrasts = [("shared_minus_frozen", "shared_async", "frozen"),
                 ("shared_minus_local_gated", "shared_async", "local_gated"),
                 ("shared_minus_no_drift_weight", "shared_async", "async_clustered"),
                 ("shared_minus_synchronous", "shared_async", "sync_gated"),
                 ("clustering", "async_clustered", "async_gated"),
                 ("coupled_gating_vs_every", "async_gated", "async_every")]
    for dataset in protocol["datasets"]:
        for eps in protocol["epsilons"]:
            arrays = {}
            for method in protocol["methods"]:
                runs = [records[dataset, seed, eps, method] for seed in protocol["seeds"]]
                metrics = [r["metrics_public_benchmark_not_dp"] for r in runs]
                assert all(m["auc"] is not None and m["ap"] is not None for m in metrics)
                row = {"auc": estimate([m["auc"] for m in metrics]), "ap": estimate([m["ap"] for m in metrics]),
                       "block_alert_auc": estimate([m["protected_block_alerts"]["auc"] for m in metrics]),
                       "update_fraction": estimate([r["mechanisms"]["updates"] / r["mechanisms"]["windows"] for r in runs]),
                       "stale_arrivals": estimate([r["mechanisms"]["stale_arrivals"] for r in runs]),
                       "prototype_growth_events": estimate([r["mechanisms"]["online_prototype_growth_events"] for r in runs]),
                       "application_payload_bytes": estimate([audits[dataset, s, eps, method]["application_payload_bytes"] for s in protocol["seeds"]]),
                       "additional_candidate_model_download_bytes": estimate([audits[dataset, s, eps, method]["additional_candidate_model_download_bytes"] for s in protocol["seeds"]])}
                for attack in ("model_score_mia", "prototype_score_mia"):
                    row[attack] = estimate([m[attack]["effective_auc"] for m in metrics]) if all(attack in m for m in metrics) else None
                tables[f"{dataset}/eps{eps:g}/{method}"] = row
                arrays[method] = [m["auc"] for m in metrics]
            if not args.stress:
                for name, a, b in contrasts:
                    comparisons.append(contrast(name, arrays[a], arrays[b], dataset, eps))
        if not args.stress:
            for eps in (2.0, 8.0):
                comparisons.append(contrast("privacy_utility_vs_unprotected", [records[dataset, s, eps, "shared_async"]["metrics_public_benchmark_not_dp"]["auc"] for s in protocol["seeds"]],
                    [records[dataset, s, 0.0, "shared_async"]["metrics_public_benchmark_not_dp"]["auc"] for s in protocol["seeds"]], dataset, eps))
    if not args.stress:
        assert len(comparisons) == 40
        holm(comparisons)
    summary = {"verified_runs": len(expected), "protocol_sha256": sha(root / "protocol.json"),
               "analysis_source_sha256": sha(Path(__file__)), "result_sha256": hashes, "cache_sha256": cache_hashes,
               "all_mechanism_checks_passed": True, "tables": tables, "comparisons": comparisons,
               "nonzero_parameter_update_windows": sum(c["nonzero_parameter_update_windows"] for c in checks),
               "privacy_collection_accounting": protocol["composition_across_all_protected_cohorts_per_dataset"],
               "limits": ["fixed public-video split, virtual clients, frozen projected appearance features, normal-only initialization",
                  "seed intervals are procedural noise/clock variation, not independent datasets or population uncertainty",
                  "deterministic nonprivate local repetitions add no independent evidence; constant contrasts have no inferred p value",
                  "one global 40-contrast Holm family per test type for the primary; raw bootstrap CIs are not simultaneous",
                  "sync comparison changes barriers, interpolation and message schedule; not isolated arrival timing",
                  "block alerts differ in temporal resolution from private local frame scores",
                  "audited payloads add all candidate cluster-model downloads; original selected-model/bank counter retained in raw runs; request/transport overhead excluded",
                  "frame-feature replacement/ideal-Gaussian protected transcript, not person-level or hardware certification",
                  "public raw-score/attack benchmark outputs and unprotected baselines are not jointly DP exports"]}
    (root / "analysis_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    lines = ["# Integrated critical implementation evidence", "", f"Verified runs: **{len(expected)}**. All recorded mechanism checks passed.", "",
             "Epsilon setting 0 denotes the unprotected public-data comparator, not epsilon-zero DP.", "",
             "| Dataset / privacy / method | Frame AUC | AP | Block-alert AUC | Updates | Application payload bytes |", "|---|---:|---:|---:|---:|---:|"]
    for key, row in tables.items():
        lines.append(f"| {key} | {row['auc']['mean']:.6f} | {row['ap']['mean']:.6f} | {row['block_alert_auc']['mean']:.6f} | {row['update_fraction']['mean']:.4f} | {row['application_payload_bytes']['mean']:.0f} |")
    lines += ["", "## Primary paired contrasts", "", "| Contrast | Dataset / privacy | AUC difference | Global Holm t / Wilcoxon p |", "|---|---|---:|---|"]
    for row in comparisons:
        lines.append(f"| {row['name']} | {row['dataset']} / {row['epsilon_setting']} | {row['difference']['mean']:+.6f} | {row.get('t_p_two_sided_global_holm')} / {row.get('wilcoxon_p_two_sided_global_holm')} |")
    lines += ["", "## Limits", ""] + ["- " + value for value in summary["limits"]]
    (root / "analysis_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"verified_runs": len(expected), "all_mechanism_checks_passed": True, "comparisons": len(comparisons)}))


if __name__ == "__main__":
    main()
