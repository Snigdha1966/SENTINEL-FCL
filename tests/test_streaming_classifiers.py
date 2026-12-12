"""Numerical checks against independent single-observation definitions."""
import pytest
import torch

from sentinel.experiments.streaming_classifiers import NearestClassMean, StreamingLDA


@pytest.mark.gpu
def test_ncm_running_means_and_euclidean_predictions():
    if not torch.cuda.is_available():
        pytest.skip("canonical test environment is the remote CUDA host")
    device = torch.device("cuda")
    m = NearestClassMean(2, 3, device)
    m.update_class_block(torch.tensor([[1., 2.], [3., 4.]], device=device), 0)
    m.update_class_block(torch.tensor([[5., 6.]], device=device), 0)
    m.update_class_block(torch.tensor([[20., 30.]], device=device), 1)
    query = torch.tensor([[3., 4.], [18., 26.]], device=device, dtype=torch.float64)
    assert torch.allclose(m.means[0], torch.tensor([3., 4.], device=device, dtype=torch.float64))
    expected = torch.cdist(query, m.means[:2]).argmin(1)
    assert torch.equal(m.scores(query).argmax(1), expected)
    assert torch.isneginf(m.scores(query)[:, 2]).all()


@pytest.mark.gpu
def test_batched_slda_matches_author_sequential_covariance_and_scores():
    if not torch.cuda.is_available():
        pytest.skip("canonical test environment is the remote CUDA host")
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(83)
    x = torch.randn(19, 5, device=device, dtype=torch.float64, generator=gen)
    groups = [(0, 4, 0), (4, 9, 1), (9, 12, 0), (12, 19, 2)]
    m = StreamingLDA(5, 3, device, shrinkage=0.07)
    means = torch.zeros_like(m.means)
    counts = torch.zeros(3, device=device, dtype=torch.float64)
    covariance = torch.ones(5, 5, device=device, dtype=torch.float64)
    n = 0
    for start, stop, label in groups:
        m.update_class_block(x[start:stop], label)
        for vec in x[start:stop]:
            residual = vec - means[label]
            covariance = (n * covariance + (n / (n + 1)) * torch.outer(residual, residual)) / (n + 1)
            means[label] += residual / (counts[label] + 1)
            counts[label] += 1
            n += 1
        assert torch.allclose(m.means, means, atol=1e-12, rtol=1e-12)
        assert torch.allclose(m.scatter / n, covariance, atol=1e-12, rtol=1e-12)
    precision = torch.linalg.pinv(0.93 * covariance + 0.07 * torch.eye(5, device=device, dtype=torch.float64), hermitian=True)
    weights = precision @ means.T
    expected = x @ weights - (means.T * weights).sum(0) / 2
    assert torch.allclose(m.scores(x), expected, atol=1e-10, rtol=1e-10)
    # Updating after a prediction must invalidate the cached linear classifier.
    m.update_class_block(x[:2], 0)
    assert m._weights is None
