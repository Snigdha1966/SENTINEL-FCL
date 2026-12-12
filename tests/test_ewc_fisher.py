import torch
import torch.nn.functional as F

from sentinel.experiments.cl_methods import EWC
from sentinel.modules.m2_online_learner import OnlineLearner


def test_empirical_fisher_does_not_cancel_opposing_example_gradients():
    device = torch.device("cuda")
    model = OnlineLearner(2, 2, use_adapter=False).to(device)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    x = torch.ones(2, 2, device=device)
    y = torch.tensor([0, 1], device=device)
    F.cross_entropy(model(x), y).backward()
    assert all(torch.count_nonzero(p.grad) == 0 for p in model.parameters())
    ewc = EWC(model, 10, device, fisher_samples=10)
    ewc.on_experience_end(model, torch.arange(2), x, y)
    assert all(torch.allclose(f, torch.full_like(f, 0.25)) for f in ewc.fisher)
    assert float(ewc.extra_loss(model, x, y)) == 0
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.5)
    penalty = ewc.extra_loss(model, x, y)
    assert float(penalty) > 0
    penalty.backward()
    assert all(torch.all(p.grad > 0) for p in model.parameters())


def test_vectorized_empirical_fisher_matches_individual_gradient_reference():
    device = torch.device("cuda")
    torch.manual_seed(14)
    model = OnlineLearner(3, 2, hidden=4).to(device)
    x = torch.randn(7, 3, device=device)
    y = torch.arange(7, device=device) % 2
    reference = [torch.zeros_like(p) for p in model.parameters()]
    for feature, label in zip(x, y):
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(feature[None]), label[None]).backward()
        for r, p in zip(reference, model.parameters()):
            r.add_(p.grad.square() / len(x))
    ewc = EWC(model, 1, device, fisher_samples=10, fisher_batch_size=3)
    ewc.on_experience_end(model, torch.arange(7), x, y)
    assert all(torch.allclose(a, b, atol=1e-7, rtol=1e-5) for a, b in zip(reference, ewc.fisher))
