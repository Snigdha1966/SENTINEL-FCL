"""Tests for FedAvg aggregation + client param round-trip (CPU-only)."""
import torch

from sentinel.federation import FederatedClient, aggregate, get_parameters, set_parameters
from sentinel.modules.m2_online_learner import OnlineLearner


def test_aggregate_weighted_mean():
    a = [torch.zeros(2, 2), torch.ones(3)]
    b = [torch.ones(2, 2) * 4, torch.ones(3) * 4]
    out = aggregate([(a, 1.0), (b, 3.0)])  # weights 1 and 3 -> mean = 3
    assert torch.allclose(out[0], torch.full((2, 2), 3.0))
    assert torch.allclose(out[1], torch.full((3,), 3.25))  # (1*1 + 3*4)/4


def test_param_set_get_roundtrip():
    m1 = OnlineLearner(8, 3)
    m2 = OnlineLearner(8, 3)
    set_parameters(m2, get_parameters(m1))
    for p, q in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p, q)


def test_client_fit_returns_params_and_count():
    torch.manual_seed(0)
    dev = torch.device("cpu")
    emb = torch.randn(200, 8)
    labels = torch.randint(0, 3, (200,))
    rows = torch.arange(200)
    client = FederatedClient(0, 8, 3, rows, emb, labels, dev, batch_size=32, local_epochs=1)
    g = get_parameters(OnlineLearner(8, 3))
    params, n, info = client.fit(g)
    assert n == 200
    assert len(params) == len(g)
    assert "d" in info
