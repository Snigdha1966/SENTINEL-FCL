"""Drift-detection scoring: F1 + latency against known change points (Section 7/9).

A detection at window step `t` matches a true change point `cp` if cp <= t <= cp+tol.
Each true change point is matched by its earliest valid detection (-> latency = t-cp).
Extra detections near an already-matched change point are ignored (sustained firing
is expected); detections not near any change point are false positives.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean


@dataclass
class DetectionScore:
    precision: float
    recall: float
    f1: float
    mean_latency: float          # in window steps, over true positives
    tp: int
    fp: int
    fn: int
    latencies: list[int]


def evaluate_drift_detection(
    detected_steps: list[int],
    true_change_points: list[int],
    tol: int = 2,
) -> DetectionScore:
    detected = sorted(set(int(d) for d in detected_steps))
    true_cps = sorted(int(c) for c in true_change_points)
    matched_cp: set[int] = set()
    latencies: list[int] = []
    tp = fp = 0
    for d in detected:
        valid = [cp for cp in true_cps if cp <= d <= cp + tol]
        new = [cp for cp in valid if cp not in matched_cp]
        if new:
            cp0 = min(new)
            matched_cp.add(cp0)
            tp += 1
            latencies.append(d - cp0)
        elif valid:
            pass  # near an already-detected change point -> not a false positive
        else:
            fp += 1
    fn = len(true_cps) - len(matched_cp)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return DetectionScore(
        precision=precision,
        recall=recall,
        f1=f1,
        mean_latency=float(mean(latencies)) if latencies else float("nan"),
        tp=tp,
        fp=fp,
        fn=fn,
        latencies=latencies,
    )
