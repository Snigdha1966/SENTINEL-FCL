import math
import pytest
import torch

from sentinel.critical_revision.privacy import (DisjointMomentSanitizer, ProtectedMoments,
    bounded_statistics, rho_from_epsilon, epsilon_from_rho)
from sentinel.critical_revision.normality import MomentMemory, NormalityLearner
from sentinel.critical_revision.async_server import Packet, ProtectedAlert, ArrivalQueue, AsyncNormalityServer
from sentinel.utils import get_device
from sentinel.critical_revision.pipeline import LoopConfig, run_loop, ProtectedClient


def moments(key="a", mean=0.2, variance=0.1):
    dev = get_device()
    m = torch.full((4,), mean, device=dev)
    return ProtectedMoments(key, m, m.square() + variance)


def test_joint_statistic_replacement_bound_and_privacy_conversion():
    device = get_device()
    x = torch.randn(32, 4, device=device) * 10
    neighbor = x.clone(); neighbor[0] = -x[0]
    a, b = bounded_statistics(x), bounded_statistics(neighbor)
    assert bool((a.norm(dim=1) <= 1.000001).all())
    assert float((a.mean(0) - b.mean(0)).norm()) <= 2 / len(x) + 1e-6
    for eps in (0.1, 1, 8, 100):
        assert epsilon_from_rho(rho_from_epsilon(eps, 1e-6), 1e-6) == pytest.approx(eps)


def test_sanitizer_memoization_overlap_filter_and_partial_public_block():
    x = torch.full((3, 4), 0.1, device=get_device())
    clean = DisjointMomentSanitizer(8, epsilon=None)
    first = clean.release("block", (0, 1, 2), x)
    assert torch.allclose(first.mean, x.mean(0))
    assert torch.equal(first.mean, clean.release("block", (0, 1, 2), -x).mean)
    with pytest.raises(ValueError, match="overlapping"):
        clean.release("other", (2, 3, 4), x)
    with pytest.raises(ValueError, match="different IDs"):
        clean.release("block", (3, 4, 5), x)
    assert clean.ledger()["released_blocks"] == 1


def test_privacy_noise_not_controlled_by_public_torch_seed():
    x = torch.zeros(8, 4, device=get_device())
    torch.manual_seed(1)
    a = DisjointMomentSanitizer(8).release("a", tuple(range(8)), x)
    torch.manual_seed(1)
    b = DisjointMomentSanitizer(8).release("a", tuple(range(8)), x)
    assert not torch.equal(a.mean, b.mean)


def test_expected_nll_matches_individual_sample_average_and_updates_without_labels():
    dev = get_device()
    x = torch.tensor([[0.1, 0.2, -0.1, 0.3], [0.3, 0.0, 0.2, -0.2]], device=dev)
    value = ProtectedMoments("train", x.mean(0), x.square().mean(0))
    model = NormalityLearner(4).to(dev)
    expected = model.expected_nll(value.mean[None], value.second[None]).mean()
    individual = model.expected_nll(x, x.square()).mean()
    assert torch.allclose(expected, individual)
    change = model.fit_moments(value, steps=2)
    assert change["parameter_delta_norm"] > 0
    with pytest.raises(TypeError):
        model.fit_moments(x)


def test_memory_budget_and_local_query_state_invariance():
    memory = MomentMemory(3)
    for i in range(10):
        memory.offer(moments(str(i), 0.01 * i))
    assert len(memory.items) == 3
    model = NormalityLearner(4).to(get_device())
    model.initialize(memory.items)
    before, bank = model.vector(), memory.payload()
    a = model.score_local(torch.zeros(4, 4, device=get_device()), memory)
    b = model.score_local(torch.ones(4, 4, device=get_device()), memory)
    assert not torch.equal(a, b)
    assert torch.equal(model.vector(), before) and torch.equal(memory.payload(), bank)


def packet(client=0, base=0, dispatch=0, arrival=1, value=1):
    dev = get_device()
    return Packet(client, 0, base, dispatch, arrival, torch.full((8,), float(value), device=dev),
                  torch.ones(2, 8, device=dev), 0.8)


def test_arrival_order_true_staleness_and_actual_update_attribution():
    dev = get_device()
    server = AsyncNormalityServer([torch.zeros(8, device=dev)])
    queue = ArrivalQueue()
    queue.push(packet(0, arrival=10)); queue.push(packet(1, arrival=1))
    first = server.receive(queue.pop())
    second = server.receive(queue.pop())
    assert first["client"] == 1 and second["client"] == 0
    assert first["model_version_staleness"] == 0 and second["model_version_staleness"] == 1
    assert second["mixing_alpha"] == pytest.approx(0.25 / math.sqrt(2))
    assert second["attribution_projection"] == pytest.approx(second["applied_update_norm"], abs=1e-6)


def test_stale_rejection_future_version_and_sync_barrier():
    dev = get_device()
    server = AsyncNormalityServer([torch.zeros(8, device=dev)], max_staleness=0)
    server.receive(packet())
    before = server.snapshot(0)[0]
    assert not server.receive(packet())["accepted"]
    assert torch.equal(before, server.snapshot(0)[0])
    with pytest.raises(ValueError, match="future"):
        server.receive(packet(base=99))
    sync = AsyncNormalityServer([torch.zeros(8, device=dev)])
    rows = sync.receive_barrier([packet(value=1), packet(1, value=3)])
    assert torch.allclose(sync.models[0], torch.full((8,), 2.0, device=dev))
    assert len(rows) == 2 and sync.versions == [1]


def test_joint_loop_queries_never_change_learning_or_outbound_transcript():
    dev = get_device()
    bootstrap = [[moments(f"boot{c}_{i}", 0.05 * c, 0.1) for i in range(10)] for c in range(2)]
    calibration = [[moments(f"cal{c}_{i}", 0.05 * c, 0.3) for i in range(4)] for c in range(2)]
    def make_stream(query_value):
        return [[(moments(f"test{c}_{i}", 0.01 * i, 0.05), torch.full((3, 4), query_value, device=dev),
                  torch.arange(3) + (c * 10 + i) * 3) for i in range(4)] for c in range(2)]
    config = LoopConfig(method="async_every", dim=4)
    a = run_loop(bootstrap, calibration, make_stream(0.0), config, 1)
    b = run_loop(bootstrap, calibration, make_stream(1.0), config, 1)
    assert a["summary"]["updates"] > 0
    assert a["protected_server_trace"] == b["protected_server_trace"]
    assert a["protected_client_trace"] == b["protected_client_trace"]
    assert a["protected_alert_trace"] == b["protected_alert_trace"]
    assert all(torch.equal(x, y) for x, y in zip(a["models"], b["models"]))
    assert not torch.equal(a["local_query_outputs"][0]["scores"], b["local_query_outputs"][0]["scores"])


def test_live_monitor_does_not_inherit_offline_calibration_history():
    bootstrap = [moments(str(i), (i % 4) * 0.1) for i in range(50)]
    client = ProtectedClient(0, bootstrap, [moments("cal")], LoopConfig(dim=4), 0)
    assert client.detector.n_updates == 1
    assert len(client.detector.d_hist) == 0 and len(client.detector._raw_hist) == 0


def test_protected_alert_does_not_advance_server_model_version():
    server = AsyncNormalityServer([torch.zeros(8, device=get_device())])
    server.receive(ProtectedAlert(0, 0, 2, 0.8, 1.5, True))
    assert server.versions == [0] and len(server.trace) == 0
    assert server.alerts[0]["protected_alarm"] is True
    alert = ProtectedAlert(0, 0, 2, 0.8, 1.5, True)
    assert len(alert.to_bytes()) == alert.payload_bytes() == 40
    update = packet()
    assert len(update.to_bytes()) == update.payload_bytes()


def test_memory_has_capacity_for_actual_online_growth():
    bootstrap = [moments(str(i), 0.1, 0.1) for i in range(50)]
    client = ProtectedClient(0, bootstrap, [moments("cal", 0.1, 0.5)], LoopConfig(method="local_always", dim=4), 0)
    assert len(client.memory.items) == 8
    row = client.observe(moments("online", 0.1, 0.05))
    assert row["did_update"] and row["prototypes_after"] == row["prototypes_before"] + 1


def test_future_block_cannot_change_earlier_predictions():
    dev = get_device()
    bootstrap = [[moments(f"boot{c}_{i}", 0.05 * c, 0.1) for i in range(10)] for c in range(2)]
    calibration = [[moments(f"cal{c}_{i}", 0.05 * c, 0.3) for i in range(4)] for c in range(2)]
    def stream(change):
        return [[(moments(f"test{c}_{i}", 0.9 if change and c == 1 and i == 3 else 0.01 * i, 0.05),
                  torch.full((3, 4), 0.1, device=dev), torch.arange(3)) for i in range(4)] for c in range(2)]
    config = LoopConfig(method="async_every", dim=4)
    first = run_loop(bootstrap, calibration, stream(False), config, 1)
    changed = run_loop(bootstrap, calibration, stream(True), config, 1)
    assert all(torch.equal(a["scores"], b["scores"]) for a, b in zip(first["local_query_outputs"][:-1], changed["local_query_outputs"][:-1]))
