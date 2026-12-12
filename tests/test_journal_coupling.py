from pathlib import Path
import importlib.util

import torch
from omegaconf import OmegaConf


def test_quota_schedules_match_each_category_and_do_not_consult_features():
    spec = importlib.util.spec_from_file_location("journal_coupling_batch", Path("scripts/journal_coupling_batch.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    lengths, counts = [100, 21, 7, 10], [31, 8, 0, 10]
    for mode in ("periodic", "random"):
        schedule = module.matched_schedule(lengths, counts, mode, 3)
        assert schedule == module.matched_schedule(lengths, counts, mode, 3)
        offset = 0
        for length, count in zip(lengths, counts):
            assert sum(schedule[offset:offset + length]) == count
            offset += length


def test_m3_intervention_leaves_shared_m2_update_mask_unchanged(monkeypatch, tmp_path):
    from sentinel.data.stream import FeatureCache
    from sentinel.experiments import m3_loop
    from sentinel.utils.logging import RunPaths
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(11)
    category = torch.arange(3).repeat_interleave(160)
    cache = FeatureCache(torch.randn(480, 4, generator=generator) + category[:, None],
                         torch.ones(480, dtype=torch.long), category + 1, category,
                         torch.arange(480), [str(i) for i in range(480)], "test", 4)
    monkeypatch.setattr(FeatureCache, "load", classmethod(lambda cls, path: cache))
    monkeypatch.setattr(m3_loop, "RunPaths", lambda **kw: RunPaths(root=tmp_path, **kw))
    cfg = OmegaConf.create({"seed": 9, "paths": {"cache": "unused"}, "backbone": {"name": "test"},
                            "m3": {"dataset": "test", "batch_size": 8, "hidden": 8, "sgd_steps": 1,
                                   "proto_budget": 6, "novelty_dist": 0, "merge_dist": 0,
                                   "event_triggered": True, "decouple_m2": False, "decouple_m3": False}})
    shared = m3_loop.run(cfg, device, "shared")
    cfg.m3.decouple_m3 = True
    independent_memory = m3_loop.run(cfg, device, "memory_independent")
    assert shared["model_initial_sha256"] == independent_memory["model_initial_sha256"]
    assert shared["update_trace"] == independent_memory["update_trace"]
    cfg.m3.decouple_m3 = False
    forced = m3_loop.run(cfg, device, "forced", forced_update_schedule=shared["update_trace"])
    assert forced["avg_accuracy"] == shared["avg_accuracy"]
    assert forced["acc_matrix"] == shared["acc_matrix"]
    assert forced["class_update_counts"] == shared["class_update_counts"]
