"""Anomaly-detection metrics (Phase 8): frame-level AUC (ROC) and AP.

Higher score => more anomalous. Labels: 1 = anomalous frame, 0 = normal.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def anomaly_scores_metrics(scores, labels) -> dict:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if len(np.unique(labels)) < 2:
        return {"auc": float("nan"), "ap": float("nan"), "n": int(len(labels)),
                "n_anomalous": int(labels.sum())}
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "n": int(len(labels)),
        "n_anomalous": int(labels.sum()),
    }
