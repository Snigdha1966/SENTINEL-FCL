"""Strict event accounting and paired raw-score sensitivity for journal revision."""
from __future__ import annotations

from sentinel.modules.m1_drift_sentinel import DriftSentinel


def strict_event_metrics(detections, change_points, tolerance):
    """Causal, one-to-one matches; duplicate/early/late alarms remain false positives.

    One alarm can match only the earliest unmatched change in its look-back interval.
    No symmetric tolerance and no discount for repeats near a previously matched change.
    """
    changes = sorted(change_points)
    unmatched = set(range(len(changes)))
    delays = []
    false_positive = 0
    for alarm in sorted(detections):
        eligible = [j for j in sorted(unmatched) if 0 <= alarm - changes[j] <= tolerance]
        if eligible:
            j = eligible[0]
            unmatched.remove(j)
            delays.append(alarm - changes[j])
        else:
            false_positive += 1
    tp = len(delays)
    precision = tp / (tp + false_positive) if tp + false_positive else 0.0
    recall = tp / len(changes) if changes else None
    return {
        "tp": tp, "fp": false_positive, "fn": len(unmatched),
        "precision": precision, "recall": recall,
        "f1": 2 * tp / (2 * tp + false_positive + len(unmatched)) if changes else None,
        "matched_delays_windows": delays,
        "mean_delay_of_matched_only": sum(delays) / len(delays) if delays else None,
        "miss_rate": len(unmatched) / len(changes) if changes else None,
        "tolerance_windows": tolerance,
    }


def replay_raw_scores(raw_scores, quantile=0.95, floor=0.6, gap=3, warmup=20):
    """Replay the exact current M1 controller; raw[0] is reference initialization.

    Bandwidths and windows are identical across controls. Only the score threshold
    parameters change. Timings of this replay are not full detector timings.
    """
    detector = DriftSentinel(quantile=quantile, min_threshold=floor, min_gap=gap, warmup=warmup)
    detections = []
    scores, thresholds = [], []
    for t, raw in enumerate(raw_scores):
        detector.n_updates += 1
        if t == 0:
            scores.append(0.0)
            thresholds.append(floor)
            continue
        score = detector._bounded(raw)
        threshold = detector._threshold()
        refractory = detector.n_updates - detector._last_fire <= gap
        event = score > threshold and detector.n_updates > warmup and not refractory
        detector.d_hist.append(score)
        if event:
            detector._last_fire = detector.n_updates
            detections.append(t)
        scores.append(score)
        thresholds.append(threshold)
    return detections, scores, thresholds
