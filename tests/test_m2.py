"""Smoke tests for the M2 online learner (CPU-only logic; no GPU needed)."""
import torch

from sentinel.modules.m2_online_learner import OnlineLearner, online_update, predict


def test_adapter_starts_near_identity():
    m = OnlineLearner(feat_dim=8, n_classes=3, use_adapter=True)
    x = torch.randn(4, 8)
    # fc2 is zero-init -> adapter output equals input at init
    assert torch.allclose(m.features(x), x, atol=1e-6)


def test_online_update_reduces_loss_on_fixed_batch():
    torch.manual_seed(0)
    m = OnlineLearner(feat_dim=16, n_classes=4, use_adapter=True)
    opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9)
    x = torch.randn(32, 16)
    y = torch.randint(0, 4, (32,))
    first = online_update(m, opt, x, y, steps=1).loss
    for _ in range(20):
        last = online_update(m, opt, x, y, steps=1).loss
    assert last < first  # overfits a fixed batch


def test_predict_shape_and_range():
    m = OnlineLearner(feat_dim=8, n_classes=5, use_adapter=False)
    x = torch.randn(7, 8)
    p = predict(m, x)
    assert p.shape == (7,)
    assert int(p.min()) >= 0 and int(p.max()) < 5
