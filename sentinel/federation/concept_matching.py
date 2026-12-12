"""Independent adaptation of Jiang/Borcea CM's client/server matching operations.

Sources: arXiv:2311.06921, equations (6), Algorithms 1/2; later CM BigData paper.
This is not author code or a reproduction of the native multi-dataset benchmark.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from sentinel.federation.client import set_parameters


@torch.no_grad()
def select_concept_model(model, parameter_sets, features, labels, chunk=4096):
    """Choose using current LOCAL TRAINING loss; no group or test labels accepted."""
    if not len(features):
        raise ValueError("concept selection requires current local training observations")
    losses = []
    model.eval()
    for parameters in parameter_sets:
        set_parameters(model, parameters)
        total = 0.0
        for start in range(0, len(features), chunk):
            total += float(F.cross_entropy(model(features[start:start + chunk]),
                                          labels[start:start + chunk], reduction="sum"))
        losses.append(total / len(features))
    return min(range(len(losses)), key=losses.__getitem__), losses


class ConceptModelBank:
    """Persistent L1 distance records and sequential closest-eligible matching.

    The published pseudocode leaves a null-candidate case unspecified. This
    implementation explicitly retains all globals when no candidate qualifies.
    Cluster iteration order is supplied by the caller and saved in run traces.
    """
    def __init__(self, parameter_sets):
        self.models = [[p.detach().clone() for p in parameters] for parameters in parameter_sets]
        self.distance_records = [float("inf")] * len(self.models)

    def match(self, cluster_models):
        matches = []
        for cluster in cluster_models:
            distances = [sum(float((p - q).abs().sum()) for p, q in zip(cluster, global_model))
                         for global_model in self.models]
            eligible = [k for k, distance in enumerate(distances) if distance < self.distance_records[k]]
            if not eligible:
                matches.append({"global": None, "distances": distances, "action": "retain_all_no_eligible_match"})
                continue
            chosen = min(eligible, key=lambda k: distances[k])
            self.models[chosen] = [p.detach().clone() for p in cluster]
            self.distance_records[chosen] = distances[chosen]
            matches.append({"global": chosen, "distances": distances, "action": "update"})
        return matches
