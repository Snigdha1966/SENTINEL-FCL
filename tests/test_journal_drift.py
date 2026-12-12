import torch

from sentinel.eval.journal_drift import replay_raw_scores, strict_event_metrics
from sentinel.modules.m1_drift_sentinel import DriftSentinel


def test_duplicates_early_and_late_alarms_count_as_false_positives():
    result = strict_event_metrics([9, 10, 11, 22, 30], [10, 20], tolerance=2)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 3, 0)
    assert result["matched_delays_windows"] == [0, 2]
    assert strict_event_metrics([], [10], 2)["miss_rate"] == 1
    assert strict_event_metrics([5], [], 2)["f1"] is None


def test_raw_replay_matches_live_m1_including_warmup_and_refractory():
    generator = torch.Generator().manual_seed(4)
    device = torch.device("cuda")
    assert torch.cuda.is_available()
    detector = DriftSentinel(min_threshold=0.6, min_gap=3)
    readings = []
    for t in range(100):
        window = torch.randn(16, 5, generator=generator).to(device) + (3 if t % 25 == 0 else 0)
        readings.append(detector.update(window))
    detections, scores, thresholds = replay_raw_scores([r.raw for r in readings])
    assert detections == [t for t, r in enumerate(readings) if r.is_drift]
    assert scores == [r.d for r in readings]
    assert thresholds == [r.threshold for r in readings]


def test_constructed_stream_metadata_preserves_covariate_category_and_gradual_onsets():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("journal_drift_benchmark", Path("scripts/journal_drift_benchmark.py"))
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    labels = torch.arange(10).repeat_interleave(5)
    windows, changes, segments = benchmark.specifications(labels, "covariate", 7)
    assert len({w["category"] for w in windows}) == 1
    assert changes == [200, 400, 600]
    assert len({w["transform_id"] for w in windows}) == 4
    windows, changes, segments = benchmark.specifications(labels, "gradual", 7)
    assert changes == [200, 460, 720]
    for change in changes:
        transition = windows[change:change + 60]
        assert all(0 < w["alpha"] < 1 and w["category"] != w["next_category"] for w in transition)
    assert len(windows) == 980
