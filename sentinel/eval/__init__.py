"""Metrics + evaluation harness (Section 9, Phase 9).

Full metric suite: Average Accuracy, Forgetting/BWT, Forward Transfer, drift-detection
F1/latency, communication cost (MB), peak memory/energy, DP-epsilon, anomaly AUC/AP.
"""
from .continual import CLMetrics, PrequentialAccuracy, compute_cl_metrics
from .drift import DetectionScore, evaluate_drift_detection
from .anomaly import anomaly_scores_metrics
from .privacy import gaussian_epsilon, membership_inference_auc, randomized_response, rr_truth_prob

__all__ = [
    "CLMetrics",
    "PrequentialAccuracy",
    "compute_cl_metrics",
    "DetectionScore",
    "evaluate_drift_detection",
    "gaussian_epsilon",
    "membership_inference_auc",
    "randomized_response",
    "rr_truth_prob",
    "anomaly_scores_metrics",
]
