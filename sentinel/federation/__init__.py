"""Flower-compatible federated simulation: client + server + FedAvg aggregation.

Built in Phase 5 (synchronous FedAvg). Phase 6 adds drift-aware async aggregation
and per-concept client clustering on top of the same `aggregate` primitive.
"""
from .client import FederatedClient, get_parameters, set_parameters
from .server import FedAvgServer, aggregate

__all__ = [
    "FederatedClient",
    "get_parameters",
    "set_parameters",
    "FedAvgServer",
    "aggregate",
]
