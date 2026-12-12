"""Tests for M3 PrototypeMemory (CPU-only)."""
import torch
import pytest

from sentinel.modules.m3_prototype_memory import PrototypeMemory


def test_first_sighting_adds_one_per_class():
    mem = PrototypeMemory(feat_dim=4, per_concept=1, merge_dist=0.0)
    mem.update(torch.zeros(8, 4), torch.zeros(8, dtype=torch.long), allow_grow=False)
    mem.update(torch.ones(8, 4), torch.ones(8, dtype=torch.long), allow_grow=False)
    assert len(mem) == 2
    assert set(mem.label.tolist()) == {0, 1}


def test_same_class_updates_not_grows_without_novelty():
    mem = PrototypeMemory(feat_dim=4, per_concept=2, novelty_dist=100.0, merge_dist=0.0)
    x = torch.randn(16, 4)
    y = torch.zeros(16, dtype=torch.long)
    mem.update(x, y, allow_grow=True)
    mem.update(x, y, allow_grow=True)  # not novel (dist < novelty_dist) -> update, no grow
    assert len(mem) == 1
    assert float(mem.count[0]) == 32.0


def test_budget_enforced():
    mem = PrototypeMemory(feat_dim=4, budget=3, per_concept=1, merge_dist=0.0)
    for cls in range(6):
        v = torch.full((4, 4), float(cls) * 10)
        mem.update(v, torch.full((4,), cls, dtype=torch.long), allow_grow=True)
    assert len(mem) <= 3


def test_replay_shapes_and_labels():
    mem = PrototypeMemory(feat_dim=4, per_concept=1, merge_dist=0.0, replay_noise=0.0)
    mem.update(torch.zeros(4, 4), torch.zeros(4, dtype=torch.long), allow_grow=False)
    mem.update(torch.ones(4, 4) * 5, torch.ones(4, dtype=torch.long), allow_grow=False)
    feats, labs = mem.replay(10)
    assert feats.shape == (10, 4)
    assert labs.shape == (10,)
    assert set(labs.tolist()).issubset({0, 1})


def test_replay_empty_returns_none():
    mem = PrototypeMemory(feat_dim=4)
    assert mem.replay(5) is None


def test_budget_merge_preserves_labels_even_when_cross_label_pair_is_closest():
    device = torch.device("cuda")
    mem = PrototypeMemory(1, budget=2, device=device, merge_dist=0, novelty_dist=0)
    mem.update(torch.tensor([[0.0], [10.0]], device=device), torch.tensor([0, 0], device=device), False)
    mem.update(torch.tensor([[10.0]], device=device), torch.tensor([0], device=device), True)
    mem.update(torch.tensor([[5.01]], device=device), torch.tensor([1], device=device), False)
    assert len(mem) == 2
    assert set(mem.label.tolist()) == {0, 1}
    assert float(mem.P[mem.label == 1][0]) == pytest.approx(5.01)
    assert mem.n_merge_events == 1
    assert mem.n_eviction_events == 0


def test_overfull_distinct_categories_evict_without_fabricating_mixed_mean():
    device = torch.device("cuda")
    mem = PrototypeMemory(1, budget=2, device=device, merge_dist=0)
    for category, count in [(0, 4), (1, 8), (2, 1)]:
        mem.update(torch.full((count, 1), category * 10.0, device=device),
                   torch.full((count,), category, dtype=torch.long, device=device), False)
    assert len(mem) == 2 and mem.n_eviction_events == 1
    assert set(mem.label.tolist()) == {0, 1}
    assert torch.equal(mem.P.flatten(), mem.label.float() * 10)


def test_supplied_replay_rng_is_reproducible_despite_global_rng_changes():
    device = torch.device("cuda")
    mem = PrototypeMemory(3, device=device, replay_noise=0.1)
    mem.update(torch.zeros(4, 3, device=device), torch.zeros(4, dtype=torch.long, device=device), False)
    mem.update(torch.ones(4, 3, device=device), torch.ones(4, dtype=torch.long, device=device), False)
    a = mem.replay(20, generator=torch.Generator(device=device).manual_seed(17))
    torch.rand(100, device=device)
    b = mem.replay(20, generator=torch.Generator(device=device).manual_seed(17))
    assert all(torch.equal(x, y) for x, y in zip(a, b))
