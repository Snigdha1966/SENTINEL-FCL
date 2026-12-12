"""Tests for continual-learning metrics (ACC / BWT / Forgetting)."""
import math

import pytest

from sentinel.eval.continual import PrequentialAccuracy, compute_cl_metrics


def test_cl_metrics_known_matrix():
    # After exp0: perfect on class0. After exp1: forgot class0 (0.5), learned class1.
    R = [[1.0, 0.0], [0.5, 1.0]]
    m = compute_cl_metrics(R)
    assert m.avg_accuracy == pytest.approx(0.75)     # mean(0.5, 1.0)
    assert m.bwt == pytest.approx(-0.5)              # 0.5 - 1.0
    assert m.forgetting == pytest.approx(0.5)        # max_prev(1.0) - 0.5


def test_cl_metrics_no_forgetting():
    R = [[1.0, 0.0], [1.0, 1.0]]
    m = compute_cl_metrics(R)
    assert m.bwt == pytest.approx(0.0)
    assert m.forgetting == pytest.approx(0.0)
    assert m.avg_accuracy == pytest.approx(1.0)


def test_cl_metrics_rejects_non_square():
    with pytest.raises(ValueError):
        compute_cl_metrics([[1.0, 0.0, 0.0]])


def test_prequential_accuracy():
    p = PrequentialAccuracy()
    p.update(3, 4)
    p.update(1, 6)
    assert p.value == pytest.approx(4 / 10)
