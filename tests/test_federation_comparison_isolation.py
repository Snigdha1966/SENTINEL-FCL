"""Fresh-state and common-initialization checks for the journal M4 controls."""
import pytest
import torch
from omegaconf import OmegaConf


@pytest.mark.gpu
def test_comparison_arms_start_clean_and_reproduce(monkeypatch, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("canonical execution is on the college CUDA host")
    from sentinel.data.stream import FeatureCache
    from sentinel.experiments import m4_async
    from sentinel.utils.logging import RunPaths
    device = torch.device("cuda")
    category = torch.arange(4).repeat_interleave(50)
    session = torch.tensor([1, 2, 3, 7, 10]).repeat_interleave(10).repeat(4)
    generator = torch.Generator().manual_seed(7)
    emb = torch.randn(200, 4, generator=generator) + category.unsqueeze(1) * 2
    cache = FeatureCache(emb, session, category + 1, category, torch.arange(200),
                         [str(i) for i in range(200)], "test", 4)
    monkeypatch.setattr(FeatureCache, "load", classmethod(lambda cls, path: cache))
    monkeypatch.setattr(m4_async, "RunPaths", lambda **kw: RunPaths(root=tmp_path, **kw))
    original = m4_async._train
    retained_clients = []
    snapshots = []

    def observe(clients, assignment, **kwargs):
        for client in clients:
            assert client.sentinel.n_updates == 0
            assert all(client is not old for old in retained_clients)
        retained_clients.extend(clients)
        snapshots.append([p.clone() for p in kwargs["initial_params"]])
        return original(clients, assignment, **kwargs)

    monkeypatch.setattr(m4_async, "_train", observe)
    cfg = OmegaConf.create({"seed": 17, "paths": {"cache": "unused"},
                            "backbone": {"name": "test"},
                            "m4a": {"dataset": "core50", "n_clients": 4, "groups": 2, "rounds": 2,
                                     "batch_size": 8, "local_epochs": 1, "sgd_steps": 1}})
    first = m4_async.run(cfg, device, "isolation_first")
    assert len(snapshots) == 5
    for snapshot in snapshots[1:]:
        assert all(torch.equal(a, b) for a, b in zip(snapshots[0], snapshot))
    second = m4_async.run(cfg, device, "isolation_second")
    for key in ("A_single_global_acc", "B_clustered_sync_acc", "C_clustered_async_acc",
                "event_only_acc", "weight_only_acc"):
        assert first[key] == second[key]
    assert not first["network_model_staleness_simulated"]
    assert first["Cdecoupled_acc"] == first["B_clustered_sync_acc"]
