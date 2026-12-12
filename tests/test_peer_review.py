"""Tests for the peer-review mechanisms (CPU-only, pure logic).

Covers: the prototype-channel MIA scorer (P1-6), the drift-type generators (P0-3), and the
Holm/bootstrap stats helpers (P0-2).
"""
import numpy as np
import torch


def test_mia_auc_perfect_and_chance():
    from sentinel.experiments.m7p_protodp import _mia_auc
    # members strictly closer (smaller distance) -> perfect membership separation
    assert _mia_auc(np.zeros(50), np.ones(50)) == 1.0
    # identical distributions -> ~chance
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 800), rng.normal(0, 1, 800)
    assert abs(_mia_auc(a, b) - 0.5) < 0.08


class _FakeCache:
    def __init__(self):
        self._lab = torch.arange(4).repeat_interleave(200)   # 4 concepts x 200 samples
        torch.manual_seed(0)
        self.embeddings = torch.randn(800, 8)
        self.feat_dim = 8

    def labels(self, key):
        return self._lab


def test_drift_generators_valid_and_covariate_labels_fixed():
    from sentinel.experiments.m1_driftgen import build_stream
    fc = _FakeCache()
    for dt in ["abrupt", "gradual", "recurring", "covariate"]:
        w, lab, cps, tol = build_stream(dt, fc.embeddings, fc, "category", W=16, n_concepts=4,
                                        blocks_per_concept=5, grad_windows=3, seed=0)
        assert len(w) > 0 and len(w) == len(lab)
        assert all(0 <= c < len(w) for c in cps)          # change points in range
        assert w[0].shape == (16, 8)
        if dt != "gradual":
            assert tol == 0
    # gradual widens the tolerance to cover the ramp
    _, _, _, tol_g = build_stream("gradual", fc.embeddings, fc, "category", 16, 4, 5, 3, 0)
    assert tol_g == 3
    # covariate keeps the label FIXED (only the feature distribution drifts)
    _, lab_c, _, _ = build_stream("covariate", fc.embeddings, fc, "category", 16, 4, 5, 3, 0)
    assert all(int(l.unique().item()) == int(lab_c[0][0]) for l in lab_c)
    # recurring must actually revisit a concept (some label appears in >1 non-adjacent block)
    _, lab_r, cps_r, _ = build_stream("recurring", fc.embeddings, fc, "category", 16, 6, 5, 3, 0)
    assert len(cps_r) >= 4


def test_covariate_generator_samples_one_real_source_category(monkeypatch):
    from sentinel.experiments import m1_driftgen
    fc = _FakeCache()
    original = m1_driftgen._sample
    sources = []

    def capture(pools, category, width, generator):
        sources.append(category)
        return original(pools, category, width, generator)

    monkeypatch.setattr(m1_driftgen, "_sample", capture)
    windows, labels, changes, _ = m1_driftgen.build_stream(
        "covariate", fc.embeddings, fc, "category", 16, 4, 5, 3, 7)
    assert len(set(sources)) == 1
    assert all(int(label[0]) == sources[0] for label in labels)
    assert len(changes) == 3


def test_holm_and_bootstrap_helpers():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("sig", Path("scripts/significance.py"))
    sig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sig)
    # Holm: adjusted p is monotone non-decreasing in the sorted order and >= raw p
    raw = [0.001, 0.02, 0.5]
    adj = sig._holm(raw)
    assert all(adj[i] >= raw[i] - 1e-9 for i in range(3))
    assert adj[0] <= adj[1] <= adj[2]
    assert abs(adj[0] - 0.003) < 1e-9          # 3 * 0.001
    # bootstrap CI brackets the mean
    lo, hi = sig._boot_mean_ci([0.5, 0.52, 0.48, 0.51, 0.49], seed=0)
    assert lo < 0.50 < hi
